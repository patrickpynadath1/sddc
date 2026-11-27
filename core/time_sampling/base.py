"""Explicit contract for training time samplers and their batch draws."""

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class TimeDraw:
    """One batch of sampled training times, optional proposal density, and row roles."""

    time: torch.Tensor
    density: torch.Tensor | None = None
    roles: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def reconstruction(self) -> torch.Tensor | None:
        return self.roles.get("reconstruction")

    @property
    def reconstruction_count(self) -> int:
        mask = self.roles.get("reconstruction")
        return 0 if mask is None else int(mask.sum().item())


def ensure_time_draw(raw, *, density=None) -> TimeDraw:
    """Normalize a Tensor or TimeDraw into a TimeDraw."""
    if isinstance(raw, TimeDraw):
        if density is not None and raw.density is None:
            return TimeDraw(raw.time, density=density, roles=raw.roles)
        return raw
    return TimeDraw(raw, density=density)


class TimeSampler:
    """Base contract for training time samplers.

    Subclasses implement ``sample(count, device, **context) -> Tensor | TimeDraw``
    and override only the capabilities they use:

    - ``min_batch``: minimum rows required per step (default 1);
    - ``sample_uniform`` / ``map_time``: view-local quantile mapping;
    - ``proposal_density`` / ``adaptation_loss``: importance-sampling variance objective;
    - ``observe_step``: detached training-loss feedback (defaults to calling ``observe``).
    """

    min_batch: int = 1
    supports_view_mapping: bool = False

    def draw_times(self, count, device, **context) -> TimeDraw:
        return ensure_time_draw(self.sample(count, device, **context))

    def sample_uniform(self, count, device, **context) -> torch.Tensor:
        return self.uniform.sample(count, device, **context)

    def map_time(self, time: torch.Tensor) -> torch.Tensor:
        return time

    def proposal_density(self, time: torch.Tensor) -> torch.Tensor | None:
        del time
        return None

    def adaptation_loss(self, result, density: torch.Tensor | None) -> torch.Tensor | None:
        del result, density
        return None

    def observe_step(
        self,
        feedback_time,
        result,
        draw: TimeDraw,
        loss_mask,
        detached_rows,
        step: int,
    ) -> None:
        del draw, detached_rows
        observe = getattr(self, "observe", None)
        if callable(observe):
            observe(feedback_time, result.total, loss_mask, step)
