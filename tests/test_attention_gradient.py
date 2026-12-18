import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel

from grad import attention
from grad.loss import student_loss


def test_qwen3vl_checkpointed_attention_gradient():
    torch.manual_seed(2026)
    config = Qwen3VLTextConfig(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
    )
    config._attn_implementation = "eager"
    model = Qwen3VLTextModel(config)
    attention.install(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    attention.set_capture_context(
        torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.bool),
        torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.bool),
        torch.tensor([0, 6]),
    )
    model(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6]]), use_cache=False)
    captured = attention.get_captured()
    loss, _ = student_loss(captured, torch.tensor([-1.0]), [torch.tensor([[0.2, 0.8]])])
    assert loss.requires_grad
    loss.backward()
    norm = model.layers[-1].self_attn.q_proj.weight.grad.norm().item()
    assert norm > 0
    attention.clear_capture_context()
