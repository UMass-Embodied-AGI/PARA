import numpy as np
import pytest
import torch

from grad import attention
from grad.loss import attach_targets, student_loss
from verl.protocol import DataProto
from verl.workers.actor import ActorConfig, RefConfig, dp_actor


def _data():
    mask = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]])
    attn = np.empty(4, dtype=object)
    attn[:] = [np.array([0.8, 0.2]), np.array([0.6, 0.4]), np.array([0.1, 0.9]), np.array([0.3, 0.7])]
    data = DataProto.from_dict(
        tensors={
            "input_ids": torch.ones(4, 6, dtype=torch.long),
            "attention_mask": torch.cat([torch.ones(4, 2, dtype=torch.long), mask], 1),
            "position_ids": torch.arange(6).expand(4, -1),
            "responses": torch.zeros(4, 4, dtype=torch.long),
            "response_mask": mask,
            "old_log_probs": torch.zeros(4, 4),
            "ref_log_probs": torch.zeros(4, 4),
            "advantages": torch.tensor([-1.0, -2.0, 1.0, 1.0])[:, None] * mask,
            "token_level_scores": torch.tensor([0.0, 0.0, 1.0, 1.0])[:, None] * torch.tensor([[1, 0, 0, 0]]),
        },
        non_tensors={"rollout_attn": attn, "uid": np.array(["g"] * 4, dtype=object)},
        meta_info={"temperature": 1.0},
    )
    return data


def test_driver_resolves_teacher_before_sharding():
    data = _data()
    teacher = data.non_tensor_batch["rollout_attn"][2]
    attach_targets(data)
    assert "rollout_attn" not in data.non_tensor_batch
    for shard in data.chunk(2):
        for target in shard.non_tensor_batch["grad_target"]:
            np.testing.assert_array_equal(target, teacher)


def test_reference_initialization_and_forward(monkeypatch):
    config = RefConfig()
    config.use_torch_compile = False
    config.micro_batch_size_per_device_for_experience = 2
    actor = dp_actor.DataParallelPPOActor(config, torch.nn.Linear(2, 2))
    seen = []

    def forward(batch, temperature, capture_attn=False):
        seen.append(capture_attn)
        return torch.zeros_like(batch["responses"], dtype=torch.float32)

    monkeypatch.setattr(actor, "_forward_micro_batch", forward)
    result = actor.compute_log_prob(_data())
    assert result.shape == (4, 4) and seen == [False, False]
    assert actor._rollout_attn_cache is None


@pytest.mark.parametrize("padding_free,sp", [(False, 1), (True, 2)])
def test_unsupported_capture_configuration_rejected(padding_free, sp):
    config = ActorConfig(grad_enable=True, padding_free=padding_free, ulysses_size=sp)
    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="GRAD requires"):
        dp_actor.DataParallelPPOActor(config, model, torch.optim.SGD(model.parameters(), lr=0.1))


def _update_gradient(monkeypatch, data, micro_size, world_size=1, total_students=2, total_tokens=10, dynamic=False):
    monkeypatch.setattr(attention, "install", lambda model: 0)
    monkeypatch.setattr(dp_actor, "tqdm", lambda x, **kw: x)
    config = ActorConfig(
        grad_enable=True,
        grad_coef=1.0,
        use_torch_compile=False,
        dynamic_batching=dynamic,
        micro_batch_size_per_device_for_update=micro_size,
    )
    config.global_batch_size_per_device = len(data)
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.5], [-0.5]]))
    actor = dp_actor.DataParallelPPOActor(config, model, torch.optim.SGD(model.parameters(), lr=0.1))
    actor.world_size = world_size
    counts = iter([total_tokens, total_students])
    monkeypatch.setattr(dp_actor.dist, "all_reduce", lambda value, **kw: value.fill_(next(counts)))

    def forward(batch, temperature, capture_attn=False):
        p = model.weight[:, 0].softmax(-1)
        attention._CTX["captured"] = [p.expand(int(mask.sum()), -1) for mask in batch["response_mask"]]
        return model.weight.sum() * torch.zeros_like(batch["responses"], dtype=torch.float32)

    monkeypatch.setattr(actor, "_forward_micro_batch", forward)
    monkeypatch.setattr(dp_actor, "compute_policy_loss", lambda **kw: (kw["log_probs"].sum() * 0.0, {}))
    saved = []

    def step():
        saved.append(model.weight.grad.clone())
        model.zero_grad()
        return torch.tensor(0.0)

    monkeypatch.setattr(actor, "_optimizer_step", step)
    actor.update_policy(data)
    return saved[0]


def test_actor_loss_and_gradient_invariant_to_microbatch_and_shards(monkeypatch):
    data = _data()
    attach_targets(data)
    whole = _update_gradient(monkeypatch, data, 4)
    single = _update_gradient(monkeypatch, data, 1)
    dynamic = _update_gradient(monkeypatch, data, 1, dynamic=True)
    torch.testing.assert_close(whole, single)
    torch.testing.assert_close(whole, dynamic)
    sharded = [_update_gradient(monkeypatch, shard, 1, world_size=2) for shard in data.chunk(2)]
    torch.testing.assert_close(whole, sum(sharded) / 2)
    weights = torch.tensor([[0.5], [-0.5]], requires_grad=True)
    p = weights[:, 0].softmax(-1)
    expected, count = student_loss([p, p], torch.tensor([-1.0, -2.0]), [np.array([0.1, 0.9])] * 2)
    expected.backward()
    assert count == 2
    torch.testing.assert_close(whole, weights.grad)


def test_old_attention_is_pooled_and_restored_after_dynamic_batching(monkeypatch):
    monkeypatch.setattr(attention, "install", lambda model: 0)
    monkeypatch.setattr(dp_actor, "tqdm", lambda x, **kw: x)
    config = ActorConfig(
        grad_enable=True, use_torch_compile=False, dynamic_batching=True, micro_batch_size_per_device_for_experience=1
    )
    model = torch.nn.Linear(1, 1)
    actor = dp_actor.DataParallelPPOActor(config, model, torch.optim.SGD(model.parameters(), lr=0.1))
    data = _data()
    data.batch["input_ids"][:, 0] = torch.arange(4)

    def forward(batch, temperature, capture_attn=False):
        assert capture_attn
        ids = batch["input_ids"][:, 0]
        attention._CTX["captured"] = [
            torch.tensor([[0.1 * (int(i) + 1), 1 - 0.1 * (int(i) + 1)]]).expand(3, -1) for i in ids
        ]
        return ids[:, None].float().expand(-1, 4)

    monkeypatch.setattr(actor, "_forward_micro_batch", forward)
    log_probs = actor.compute_log_prob(data)
    torch.testing.assert_close(log_probs[:, 0], torch.arange(4).float())
    for i, target in enumerate(actor._rollout_attn_cache):
        assert target.shape == (2,)
        np.testing.assert_allclose(target, [0.1 * (i + 1), 1 - 0.1 * (i + 1)], atol=1e-6)
