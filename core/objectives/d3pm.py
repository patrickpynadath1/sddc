"""Absorbing D3PM variational objective including clean-input reconstruction."""

import torch


class D3PMAbsorbingObjective:
    def __init__(self, mask_index, steps=1000):
        self.mask_index, self.steps = mask_index, steps

    def __call__(self, prediction, state, targets, keep, reconstruction):
        dt = 1 / self.steps
        time = (1 - keep[:, None]).clamp(0, 1 - 1e-4)
        if torch.any(time <= 0):
            raise ValueError("D3PM loss requires positive corruption time")
        clean_log_probability = prediction.gather(-1, targets[..., None]).squeeze(-1)
        mask_probability = prediction[..., self.mask_index].exp()
        log_normalizer = torch.log1p(keep[:, None] * mask_probability / time)
        # Exact absorbing D3PM KL: alpha_s = keep + dt, (1 - alpha_s) = time - dt.
        # At the first step (time <= dt), 1 - weight == 0 and the second term vanishes.
        weight = dt / time
        prev_time = (time - dt).clamp_min(1e-30)
        prev_ratio = torch.where(
            time > dt, (keep[:, None] + dt) / prev_time, torch.zeros_like(time)
        )
        bound = weight * (log_normalizer - clean_log_probability) + (1 - weight) * (
            log_normalizer - torch.log1p(prev_ratio * mask_probability)
        )
        reconstruction_ce = -reconstruction.gather(-1, targets[..., None]).squeeze(-1)
        return reconstruction_ce + self.steps * bound * state.eq(self.mask_index)
