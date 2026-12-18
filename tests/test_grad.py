import math

import torch

from grad import grad_loss, visual_attention


def test_visual_softmax_precedes_head_and_response_pooling():
    q = torch.tensor([[[0.0], [1.0]], [[1.0], [2.0]]], requires_grad=True)
    k = torch.tensor([[[0.0], [1.0]], [[1.0], [0.0]]])
    p = visual_attention(q, k)
    expected = (0.5 + 1.0 + torch.sigmoid(torch.tensor(2.0))) / 4
    torch.testing.assert_close(p, torch.stack([expected, 1 - expected]))
    p[0].backward()
    assert q.grad.abs().sum() > 0


def test_shortest_best_sibling_and_no_teacher_gradient():
    old = torch.tensor([[[1., 0.], [0., 1.], [1., 0.]]], requires_grad=True)
    cur = old.detach().clone().requires_grad_()
    loss = grad_loss(cur, old, torch.tensor([[1, 1, 0]]), torch.tensor([[1., 1., -2.]]),
                     torch.tensor([[10, 2, 3]]))
    torch.testing.assert_close(loss, torch.tensor(2 * math.log(2)))
    loss.backward()
    assert old.grad is None
    assert cur.grad[0, :2].count_nonzero() == 0
    assert torch.isfinite(cur.grad).all()


def test_students_are_averaged_across_groups_and_invalid_teachers_are_skipped():
    old = torch.tensor([[[0., 0.], [0., 1.], [1., 0.]], [[1., 0.], [1., 0.], [1., 0.]]])
    rewards = torch.tensor([[2., 1., 0.], [1., 0., 0.]])
    adv = torch.tensor([[1., 0., -1.], [2., -1., -1.]])
    loss = grad_loss(old, old, rewards, adv, torch.tensor([[1, 3, 10], [1, 1, 1]]))
    torch.testing.assert_close(loss, torch.tensor(math.log(2) / 3))


def test_flat_rewards_give_a_differentiable_zero():
    current = torch.rand(2, 8, 5, requires_grad=True)
    flat = torch.zeros(2, 8)
    loss = grad_loss(current, current.detach(), flat, flat, torch.ones_like(flat))
    loss.backward()
    assert loss.item() == 0 and current.grad.count_nonzero() == 0
