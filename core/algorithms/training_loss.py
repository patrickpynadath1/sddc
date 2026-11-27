"""Shared token-level loss reduction."""


def reduce_token_loss(per_token, loss_mask):
    weights = loss_mask.to(per_token)
    count = weights.sum()
    if count <= 0:
        raise ValueError("loss mask must include at least one target")
    total = (per_token * weights).sum()
    return {
        "loss": total / count,
        "loss_sum": total.detach(),
        "num_tokens": count.detach(),
    }
