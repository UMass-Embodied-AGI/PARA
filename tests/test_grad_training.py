import numpy as np
import pytest
import torch


from grad import attention
from grad.loss import best_sibling_targets, student_loss


def dist(rows, n, grad=False):
    x = torch.rand(rows, n) + 1e-3
    x = x / x.sum(-1, keepdim=True)
    return x.requires_grad_(grad)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)
    attention.clear_capture_context()
    yield
    attention.clear_capture_context()


def test_target_uses_reward_and_shortest_tie():
    arrays = [np.array([0.9, 0.1]), np.array([0.1, 0.9]), np.array([0.4, 0.6])]
    targets = best_sibling_targets(arrays, ["g"] * 3, [1.0, 1.0, 0.0], [100, 10, 20])
    assert all(t is arrays[1] for t in targets)


def test_invalid_teacher_is_ineligible():
    arrays = [np.array([0.2, 0.8]), None, np.array([np.nan, 1.0]), np.zeros(2), np.array([0.7, 0.3])]
    targets = best_sibling_targets(arrays, ["g"] * 5, [1, 9, 9, 9, 0], [1] * 5)
    assert targets[0] is arrays[0] and targets[4] is arrays[0]
    assert all(targets[i] is None for i in (1, 2, 3))


def test_flat_groups_have_no_negative_student_loss():
    arrays = [np.ones(3)] * 2
    targets = best_sibling_targets(arrays, ["g"] * 2, [1.0, 1.0], [1, 2])
    loss, count = student_loss([dist(1, 3), dist(1, 3)], torch.zeros(2), targets)
    assert count == 0 and loss == 0


@pytest.mark.parametrize("adv,active", [(-1.5, True), (1.5, False), (0.0, False)])
def test_only_below_average_rollouts_are_supervised(adv, active):
    loss, n = student_loss([dist(5, 12)], torch.tensor([adv]), [dist(7, 12)])
    assert n == int(active)
    assert (float(loss) > 0) == active


def test_weight_is_negative_advantage():
    cur, tgt = dist(5, 12), dist(7, 12)
    l1 = student_loss([cur], torch.tensor([-1.0]), [tgt])[0]
    l3 = student_loss([cur], torch.tensor([-3.0]), [tgt])[0]
    assert abs(float(l3) - 3 * float(l1)) < 1e-6


def test_target_is_detached_and_loss_pulls_toward_it():
    cur, tgt = dist(5, 9, grad=True), dist(5, 9, grad=True)
    student_loss([cur], torch.tensor([-1.0]), [tgt])[0].backward()
    assert cur.grad is not None and float(cur.grad.abs().sum()) > 0
    assert tgt.grad is None
    t, far = dist(1, 9), dist(1, 9)
    near = 0.8 * t + 0.2 * far
    assert float(student_loss([near], torch.tensor([-1.0]), [t])[0]) < float(
        student_loss([far], torch.tensor([-1.0]), [t])[0]
    )


def test_no_target_is_a_noop():
    loss, n = student_loss([dist(5, 12)], torch.tensor([-1.0]), [None])
    assert loss == 0 and n == 0


@pytest.mark.parametrize(
    "captured,tgt",
    [
        ([None], [dist(3, 12)]),
        ([dist(5, 12)], [dist(3, 13)]),
        ([torch.full((2, 12), float("nan"))], [dist(3, 12)]),
    ],
)
def test_selected_student_capture_failure_is_an_error(captured, tgt):
    with pytest.raises(ValueError):
        student_loss(captured, torch.tensor([-1.0]), tgt)


def test_positive_students_do_not_dilute_loss():
    cur, tgt = dist(5, 12), dist(3, 12)
    one, _ = student_loss([cur], torch.tensor([-1.0]), [tgt])
    mixed, n = student_loss([cur, cur, cur], torch.tensor([-1.0, 0.0, 1.0]), [tgt] * 3)
    torch.testing.assert_close(one, mixed)
    assert n == 1


def test_padded_2d_advantages_reduce_to_sequence_mean():
    cur, tgt = dist(5, 12), dist(3, 12)
    adv = torch.zeros(1, 6)
    adv[0, :3] = -2.0
    a = student_loss([cur], adv, [tgt])[0]
    b = student_loss([cur], torch.tensor([-2.0]), [tgt])[0]
    assert abs(float(a) - float(b)) < 1e-9


def test_capture_slice_is_softmax_over_visual_keys_then_head_mean():
    heads, d = 4, 8
    cu = torch.tensor([0, 6, 12])
    img = torch.zeros(12, dtype=torch.bool)
    img[[0, 1, 6, 7, 8]] = True
    rsp = torch.zeros(12, dtype=torch.bool)
    rsp[[4, 5, 10, 11]] = True
    q, k = torch.randn(1, heads, 12, d), torch.randn(1, heads, 12, d)
    attention.set_capture_context(img, rsp, cu)
    attention._capture_slice(q, k)
    out = attention.get_captured()
    assert [tuple(o.shape) for o in out] == [(2,), (3,)]
    ref = torch.softmax(q[0][:, [4, 5]] @ k[0][:, [0, 1]].transpose(-1, -2) * d**-0.5, -1).mean((0, 1))
    assert torch.allclose(out[0], ref, atol=1e-6)
    assert torch.allclose(out[1].sum(), torch.tensor(1.), atol=1e-6)
