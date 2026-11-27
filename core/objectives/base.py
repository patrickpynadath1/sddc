"""Explicit contracts for training objectives and per-step context snapshots."""

from dataclasses import dataclass

import torch

from core.objectives.weighting import ObjectiveResult  # noqa: F401


@dataclass(frozen=True)
class ViewSnapshot:
    """One diffusion view paired with its sampled state and local schedule point."""

    view: object
    state: torch.Tensor
    point: object

    @property
    def process(self):
        return self.view.process

    @property
    def schedule(self):
        return self.view.schedule

    @property
    def representation(self):
        return self.view.representation

    @property
    def coefficients(self):
        return self.point.coefficients

    @property
    def time(self):
        return self.point.time


@dataclass(frozen=True)
class StepContext:
    """Structured per-step context passed to context-aware objectives."""

    draw: object
    views: tuple[ViewSnapshot, ...]
    loss_mask: torch.Tensor
    corruption_mask: torch.Tensor
    detached_rows: torch.Tensor | None = None

    @property
    def time(self):
        return self.draw.time

    @property
    def time_draw(self):
        return self.draw

    @property
    def time_density(self):
        return self.draw.density

    @property
    def alpha(self):
        if len(self.views) != 1:
            return None
        return getattr(self.views[0].coefficients, "alpha", None)

    @property
    def sigma(self):
        if len(self.views) != 1:
            return None
        return getattr(self.views[0].coefficients, "sigma", None)

    @property
    def processes(self):
        return tuple(snapshot.process for snapshot in self.views)

    @property
    def coefficients(self):
        return tuple(snapshot.coefficients for snapshot in self.views)

    @property
    def states(self):
        return tuple(snapshot.state for snapshot in self.views)

    @property
    def representations(self):
        return tuple(snapshot.representation for snapshot in self.views)

    @property
    def schedules(self):
        return tuple(snapshot.schedule for snapshot in self.views)


class Objective:
    """Base contract for training objectives."""

    requires_context: bool = False
    supports_sequence_layout: bool = True

    def validate_recipe(self, views, time_sampler, *, synchronize_committed=False):
        """Validate build-time compatibility with views and time sampler."""
        del views, time_sampler, synchronize_committed
