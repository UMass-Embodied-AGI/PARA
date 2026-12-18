import numpy as np
import torch


_EPS = 1e-30


def best_sibling_targets(attn_list, uids, seq_scores, response_lengths):
    n = len(attn_list)
    if not all(len(x) == n for x in (uids, seq_scores, response_lengths)):
        raise ValueError("Sibling metadata must have the same batch length")
    targets = np.empty(n, dtype=object)
    targets[:] = None
    groups = {}
    for b, attn in enumerate(attn_list):
        if attn is None:
            continue
        a = np.asarray(attn)
        if a.ndim not in (1, 2) or not a.size or not np.isfinite(a).all() or (a < 0).any():
            continue
        if (a.sum(axis=-1) <= 0).any() or not np.isfinite(seq_scores[b]) or response_lengths[b] <= 0:
            continue
        groups.setdefault(uids[b], []).append(b)
    for idxs in groups.values():
        if len({np.asarray(attn_list[b]).shape[-1] for b in idxs}) != 1:
            raise ValueError("Siblings must share the same visual-token layout")
        best = min(idxs, key=lambda b: (-float(seq_scores[b]), int(response_lengths[b]), b))
        for b in idxs:
            targets[b] = attn_list[best]
    return targets


def attach_targets(batch):
    batch.non_tensor_batch["grad_target"] = best_sibling_targets(
        batch.non_tensor_batch.pop("rollout_attn"),
        batch.non_tensor_batch["uid"],
        batch.batch["token_level_scores"].sum(-1).detach().cpu().numpy(),
        batch.batch["response_mask"].sum(-1).detach().cpu().numpy(),
    )


def _jsd(p, q):
    log_m = ((p + q) / 2).clamp_min(_EPS).log()

    def kl(x):
        return (x * (x.clamp_min(_EPS).log() - log_m)).sum(-1)

    return (kl(p) + kl(q)) / 2


def _seq_adv(advantages, b):
    if advantages.dim() == 2:
        row = advantages[b]
        nz = row[row != 0]
        return nz.mean() if nz.numel() else row.new_zeros(())
    return advantages[b]


def pool(p):
    v = p.mean(dim=0) if p.dim() == 2 else p
    return v / v.sum().clamp_min(_EPS)


def student_count(advantages, targets):
    if len(targets) != len(advantages):
        raise ValueError("One target is required per sample")
    return sum(t is not None and bool(_seq_adv(advantages, b) < 0) for b, t in enumerate(targets))


def student_loss(captured, advantages, targets):
    if captured is None or len(captured) != len(advantages):
        raise ValueError("Attention capture is missing or has the wrong batch length")
    if targets is None or len(targets) != len(captured):
        raise ValueError("Globally resolved targets are required")
    terms = []
    for b, tgt in enumerate(targets):
        adv = _seq_adv(advantages, b).detach()
        if tgt is None or adv >= 0:
            continue
        p_cur = captured[b]
        if p_cur is None or not p_cur.numel() or not torch.isfinite(p_cur).all():
            raise ValueError("Invalid current attention for a selected GRAD student")
        tgt = torch.as_tensor(tgt, dtype=p_cur.dtype, device=p_cur.device).detach()
        if tgt.shape[-1] != p_cur.shape[-1] or not torch.isfinite(tgt).all():
            raise ValueError("Invalid sibling attention target")
        if (p_cur < 0).any() or (tgt < 0).any() or (p_cur.sum(-1) <= 0).any() or (tgt.sum(-1) <= 0).any():
            raise ValueError("Attention distributions must have positive mass")
        terms.append(-adv * _jsd(pool(p_cur), pool(tgt)))
    if not terms:
        return advantages.new_zeros(()), 0
    return torch.stack(terms).mean(), len(terms)


def grad_loss(current, old, rewards, advantages, lengths):
    if current.ndim != 3 or old.shape != current.shape:
        raise ValueError("Expected aligned current and old visual attention")
    if any(x.shape != current.shape[:2] for x in (rewards, advantages, lengths)):
        raise ValueError("Expected one reward, advantage and length per rollout")

    groups, siblings = current.shape[:2]
    targets = best_sibling_targets(
        old.detach().float().flatten(0, 1).cpu().numpy(),
        np.repeat(np.arange(groups), siblings),
        rewards.detach().float().flatten().cpu().numpy(),
        lengths.detach().flatten().cpu().numpy(),
    )
    loss, count = student_loss(current.float().flatten(0, 1), advantages.flatten(), targets)
    return loss if count else current[:0].sum()
