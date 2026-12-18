"""Group-Relative Attention Distillation (Section 5)."""

import torch


def visual_attention(response_q, visual_k):
    """Pool one rollout's last-layer Q and K, each [heads, unpadded tokens, dim]."""
    scores = response_q @ visual_k.transpose(-1, -2)
    return (scores.float() / response_q.size(-1) ** 0.5).softmax(-1).mean((0, 1))


def grad_loss(current, old, rewards, advantages, lengths):
    """Mean weighted JSD over valid negative students from complete rollout groups.

    current and old: [groups, siblings, visual tokens], zero-padded if needed.
    rewards, advantages and unpadded response lengths: [groups, siblings].
    Use zero attention for an unavailable rollout.
    """
    if current.ndim != 3 or old.shape != current.shape:
        raise ValueError("Expected aligned current and old visual attention")
    if any(x.shape != current.shape[:2] for x in (rewards, advantages, lengths)):
        raise ValueError("Expected one reward, advantage and length per rollout")

    with torch.no_grad():
        valid = torch.isfinite(old).all(-1) & (old >= 0).all(-1) & (old.sum(-1) > 0)
        valid &= torch.isfinite(rewards) & (lengths > 0)
        best = rewards.float().masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
        tied = valid & (rewards == best)
        teacher = lengths.float().masked_fill(~tied, torch.inf).argmin(1)
        group, student = (valid & (advantages < 0)).nonzero(as_tuple=True)
        target = old[group, teacher[group]].detach().float()
        weight = -advantages[group, student].detach()

    p = current[group, student].float()
    if not group.numel():
        return p.sum()  # differentiable zero
    if not torch.isfinite(p).all() or (p < 0).any() or (p.sum(-1) <= 0).any():
        raise ValueError("Missing or invalid attention for a selected student")

    p = p / p.sum(-1, keepdim=True)
    q = target / target.sum(-1, keepdim=True)
    log_m = ((p + q) / 2).clamp_min(1e-30).log()

    def kl_to_mean(x):
        return (x * (x.clamp_min(1e-30).log() - log_m)).sum(-1)

    jsd = (kl_to_mean(p) + kl_to_mean(q)) / 2
    return (weight * jsd).mean()
