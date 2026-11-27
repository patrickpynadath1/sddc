"""Unified single-view and multi-view diffusion algorithm built on explicit contracts."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace

import torch
from torch.nn import functional as F

from core.algorithms.adaptive import observe_training_loss, validate_adaptive_feedback
from core.algorithms.posterior import PosteriorDiffusion
from core.algorithms.views import ViewPoint, clamp, point
from core.contracts import IncompatibleRecipeError, IncompatibleRecipeValueError
from core.modifiers.self_conditioning.gradient_routing import detach_selected
from core.modifiers.self_conditioning.prediction import select_batch
from core.objectives.base import ObjectiveResult, StepContext, ViewSnapshot
from core.time_sampling.base import TimeSampler, ensure_time_draw


def detach_rows(value, rows):
    """Detach the given batch rows of a tensor, tuple or coefficient dataclass."""
    if rows is None:
        return value
    if torch.is_tensor(value):
        return detach_selected(value, rows)
    if isinstance(value, tuple):
        return tuple(detach_rows(item, rows) for item in value)
    if is_dataclass(value):
        return replace(
            value,
            **{
                f.name: detach_rows(getattr(value, f.name), rows)
                for f in fields(value)
            },
        )
    return value


def _pure_noise_points(points):
    if len(points) != 1 or not isinstance(points[0].coefficients, tuple):
        raise IncompatibleRecipeValueError("pure-noise training needs one keep-rate view")
    keep, derivative = points[0].coefficients
    return (ViewPoint(points[0].time, (torch.zeros_like(keep), derivative)),)


class DiffusionAlgorithm(PosteriorDiffusion):
    """One or more diffusion views, a shared network, and four explicit contracts.

    - ``TimeSampler``: ``min_batch``, ``draw_times() -> TimeDraw``,
      ``sample_uniform()`` / ``map_time()`` (for ``adaptive_time_views``),
      ``proposal_density()``, ``adaptation_loss()``, and ``observe_step()``.
    - ``Objective``: ``validate_recipe()``, ``supports_sequence_layout``,
      ``requires_context``, returning tokenwise loss or ``ObjectiveResult``.
    - ``Schedule``: stateless ``evaluate(time, adapt=True) -> (coeffs, handle)``
      stored on the local ``ViewPoint`` (never on ``self``) and wired by
      ``apply_adaptation()`` only during training.
    - ``Parameterization``: ``validate_views()`` and ``adjust_logits()``;
      ``PredictionCoordinator.plan_training()`` owns self-conditioning routing.
    """

    supports_sequence_layout = True
    prediction_kind = "posterior"
    clamp_observed = True

    def __init__(
        self,
        model,
        predictor,
        time_sampler,
        objective,
        length=180,
        prediction=None,
        synchronize_committed=False,
        adaptive_time_views=None,
        views=None,
        corrupt_all=False,
    ):
        super().__init__(prediction)
        if isinstance(views, Mapping):
            views = list(views.values())
        if not views:
            raise IncompatibleRecipeError(
                "DiffusionAlgorithm requires at least one DiffusionView in views"
            )
        if not callable(getattr(predictor, self._pathway("training"), None)):
            raise IncompatibleRecipeError(
                f"DiffusionAlgorithm requires a parameterization with {self._pathway('training')}"
            )
        for view in views:
            validate_adaptive_feedback(view.schedule, predictor)
            validate_adaptive_feedback(view.time_map, predictor)
            if (
                getattr(view.process, "prediction_kind", "posterior")
                != self.prediction_kind
            ):
                raise IncompatibleRecipeError(
                    "hybrid views must consume clean-token posteriors; "
                    "for uniform noise select process=uniform_posterior "
                    "(PosteriorUniformProcess), not the plug-in uniform process"
                    if self.prediction_kind == "posterior"
                    else f"{type(self).__name__} requires {self.prediction_kind} processes"
                )
        self.model, self.predictor = model, predictor
        self.views = torch.nn.ModuleList(views)
        input_slot = self._input_slot()
        validate_views = getattr(input_slot, "validate_views", None)
        if callable(validate_views):
            validate_views(self.views)
        self.time_sampler, self.objective = time_sampler, objective
        self.length = length
        self.synchronize_committed = bool(synchronize_committed)
        self.corrupt_all = bool(corrupt_all)
        self.adaptive_time_views = tuple(adaptive_time_views or ())
        if self.adaptive_time_views:
            if any(
                type(i) is not int or i < 0 or i >= len(self.views)
                for i in self.adaptive_time_views
            ):
                raise IncompatibleRecipeValueError(
                    "adaptive_time_views must contain valid view indices"
                )
            if not getattr(time_sampler, "supports_view_mapping", False):
                raise IncompatibleRecipeError(
                    "view-local adaptive time requires a sampler with uniform draws "
                    "and a quantile map"
                )
        if hasattr(predictor, "validate_views"):
            predictor.validate_views(self.views)
        if hasattr(objective, "validate_recipe"):
            objective.validate_recipe(
                self.views,
                time_sampler,
                synchronize_committed=self.synchronize_committed,
            )
        self.validate_prediction()

    def _input_slot(self):
        cursor = self.model
        while hasattr(cursor, "model"):
            cursor = cursor.model
        return getattr(cursor, "input", None)

    def _snapshots(self, states, points):
        return tuple(
            ViewSnapshot(view, state, local_point)
            for view, state, local_point in zip(self.views, states, points)
        )

    def points(
        self,
        global_time,
        *,
        training=False,
        adapt=False,
        corruption_mask=None,
        sequence_layout=None,
    ):
        adaptive_time = (
            self.time_sampler.map_time(global_time)
            if self.adaptive_time_views
            else global_time
        )
        return tuple(
            point(
                view,
                adaptive_time if index in self.adaptive_time_views else global_time,
                training=training,
                adapt=adapt,
                corruption_mask=corruption_mask,
                sequence_layout=sequence_layout,
            )
            for index, view in enumerate(self.views)
        )

    def model_inputs(self, states, points, global_time):
        prepare_states = getattr(self._input_slot(), "prepare_states", None)
        if callable(prepare_states):
            states = prepare_states(states, self.views)
        return states, points, global_time

    def prediction_mean(self, probabilities):
        # Exactly one fused vector is fed back, regardless of view count.
        return self.model.clean_embedding(
            probabilities, [view.representation for view in self.views]
        )

    def _corrupt(
        self, tokens, points, corruption_mask, detached_rows=None, *, training=False
    ):
        """Noisy state per view (override for e.g. condition dropout)."""
        del training
        return tuple(
            view.process.corrupt_state(
                detach_rows(view.representation.encode(tokens), detached_rows),
                local.coefficients,
                corruption_mask,
            )
            for view, local in zip(self.views, points)
        )

    def _step_context(
        self, draw, states, points, loss_mask, corruption_mask, detached_rows
    ):
        return StepContext(
            draw=draw,
            views=self._snapshots(states, points),
            loss_mask=loss_mask,
            corruption_mask=corruption_mask,
            detached_rows=detached_rows,
        )

    def _objective(self, objective, prediction, tokens, step_context):
        """Per-token loss (override for objectives with another signature)."""
        if getattr(objective, "requires_context", False):
            return objective(prediction, tokens, context=step_context)
        return objective(prediction, tokens)

    def _observe(
        self,
        sampler,
        feedback_time,
        draw,
        points,
        prediction,
        tokens,
        result,
        loss_mask,
        detached_rows,
        step,
    ):
        """Training-loss feedback to the time sampler and each view's schedules."""
        if isinstance(sampler, TimeSampler):
            sampler.observe_step(
                feedback_time, result, draw, loss_mask, detached_rows, step
            )
        else:
            observe = getattr(sampler, "observe", None)
            if callable(observe):
                observe(feedback_time, result.total, loss_mask, step)
        for view, local in zip(self.views, points):
            observe_training_loss(
                view.time_map,
                draw.time,
                prediction,
                tokens,
                result.total,
                loss_mask,
                step=step,
                training=True,
            )
            observe_training_loss(
                view.schedule,
                local.time,
                prediction,
                tokens,
                result.total,
                loss_mask,
                step=step,
                training=True,
            )
            if local.adaptation is not None:
                view.schedule.apply_adaptation(
                    local.adaptation, result, draw, loss_mask, detached_rows
                )

    def _observed(self, states):
        for state in states:
            if state.ndim == 2 and state.dtype in (torch.int32, torch.int64):
                return state
        return torch.zeros(
            states[0].shape[:2], dtype=torch.long, device=states[0].device
        )

    def _logits_transform(self, states, points, detached_rows=None):
        snapshots = self._snapshots(states, points)
        adjust = getattr(self.predictor, "adjust_logits", None)
        if adjust is None:
            return self.prediction_logits
        return lambda logits: adjust(
            self.prediction_logits(logits), snapshots, detached_rows
        )

    def training_prediction(self, *state, selected=None, fixed=None):
        options = {
            key: value
            for key, value in dict(selected=selected, fixed=fixed).items()
            if value is not None
        }
        return self._prediction(self._pathway("training"), *state, **options)

    def _clean_feedback(self, fixed, selected):
        """Bootstrap feedback: the clean token's mean at uncorrupted positions."""
        tokens, corruption_mask = fixed
        rows = tokens[selected]
        keep = ~corruption_mask[selected].bool()[..., None]
        width = getattr(self.model, "output_width", self.model.vocab_size)

        def transform(feedback):
            clean = self.prediction_mean(F.one_hot(rows, width).float()).detach()
            return torch.where(keep, clean.to(feedback), feedback)

        return transform

    def _prediction(
        self,
        pathway,
        states,
        points,
        global_time,
        trajectory=None,
        *,
        selected=None,
        fixed=None,
    ):
        options = {}
        routed = selected
        needs_bootstrap_plan = (
            pathway == self._pathway("training")
            and trajectory is None
            and self.prediction.enabled
            and (
                selected is not None
                or fixed is not None
                or type(self.predictor).adjust_logits
                is not getattr(
                    type(self.predictor).__mro__[-2], "adjust_logits", None
                )
            )
        )
        if needs_bootstrap_plan:
            if selected is None:
                selected = self.prediction.select(
                    len(states[0]), states[0].device, self.model.training
                )
            options["selected"] = selected
            options["bootstrap_logits_transform"] = self._logits_transform(
                select_batch(states, selected), select_batch(points, selected)
            )
            if fixed is not None and self.prediction.source == "posterior_mean":
                options["bootstrap_feedback_transform"] = self._clean_feedback(
                    fixed, selected
                )
        result = self.prediction.predict(
            self.model,
            self.predictor,
            self.model_inputs(states, points, global_time),
            self._observed(states),
            pathway,
            mean=self.prediction_mean,
            logits_transform=self._logits_transform(states, points, routed),
            trajectory=trajectory,
            training_pathway=self._pathway("training"),
            **options,
        )
        if not self.clamp_observed:
            return result
        for view, state in zip(self.views, states):
            observed_tokens = getattr(view.process, "observed_tokens", None)
            if observed_tokens is not None:
                observed, committed = observed_tokens(state)
                fixed_logits = torch.full_like(result, -torch.inf)
                fixed_logits.scatter_(
                    -1, observed.clamp_max(result.shape[-1] - 1)[..., None], 0
                )
                result = torch.where(committed[..., None], fixed_logits, result)
        return result

    def _draw_times(self, sampler, batch, device, time_context):
        if self.adaptive_time_views:
            time = sampler.sample_uniform(batch, device, **time_context)
            feedback_time = sampler.map_time(time)
            density = sampler.proposal_density(feedback_time)
            return ensure_time_draw(time, density=density), feedback_time
        if isinstance(sampler, TimeSampler):
            draw = sampler.draw_times(batch, device, **time_context)
        else:
            draw = ensure_time_draw(sampler.sample(batch, device, **time_context))
        density = (
            draw.density
            if draw.density is not None
            else (
                sampler.proposal_density(draw.time)
                if isinstance(sampler, TimeSampler)
                else None
            )
        )
        return ensure_time_draw(draw, density=density), draw.time

    def loss(
        self,
        tokens,
        loss_mask,
        corruption_mask=None,
        *,
        step=0,
        training=False,
        sequence_layout=None,
        time_sampler=None,
        objective=None,
        pure_noise=False,
        **time_context,
    ):
        sampler = self.time_sampler if time_sampler is None else time_sampler
        objective = self.objective if objective is None else objective
        minimum = sampler.min_batch if isinstance(sampler, TimeSampler) else 1
        if len(tokens) < minimum:
            if sequence_layout is not None:
                raise ValueError(
                    "batch replication does not combine with sequence layouts"
                )
            repeats = -(-minimum // len(tokens))
            result = self.loss(
                tokens.repeat(repeats, 1),
                loss_mask.repeat(repeats, 1),
                None if corruption_mask is None else corruption_mask.repeat(repeats, 1),
                step=step,
                training=training,
                time_sampler=time_sampler,
                objective=objective,
                pure_noise=pure_noise,
                **time_context,
            )
            result["loss_sum"] = result["loss_sum"] / repeats
            result["num_tokens"] = result["num_tokens"] / repeats
            return result
        if sequence_layout is not None and not getattr(
            objective, "supports_sequence_layout", True
        ):
            raise IncompatibleRecipeValueError(
                f"{type(objective).__name__} does not support block sequence layouts"
            )
        if self.corrupt_all:
            corruption_mask = torch.ones_like(loss_mask, dtype=torch.bool)
        elif corruption_mask is None:
            corruption_mask = loss_mask
        if self.adaptive_time_views and time_sampler is not None:
            raise IncompatibleRecipeValueError(
                "per-call time samplers do not combine with adaptive views"
            )
        draw, feedback_time = self._draw_times(
            sampler, len(tokens), tokens.device, time_context
        )
        detached_rows, fixed_clean = self.prediction.plan_training(
            len(tokens), tokens.device, training, tokens, corruption_mask
        )
        points = self.points(
            draw.time,
            training=True,
            adapt=training,
            corruption_mask=corruption_mask,
            sequence_layout=sequence_layout,
        )
        if pure_noise:
            if getattr(objective, "requires_context", False):
                raise IncompatibleRecipeValueError(
                    "pure-noise training requires an unweighted CE objective"
                )
            points = _pure_noise_points(points)
        if detached_rows is not None:
            points = tuple(
                ViewPoint(
                    local.time,
                    detach_rows(local.coefficients, detached_rows),
                    adaptation=local.adaptation,
                )
                for local in points
            )
        states = self._corrupt(
            tokens,
            points,
            corruption_mask,
            detached_rows=detached_rows,
            training=training,
        )
        if self.synchronize_committed:
            states = self._synchronize_committed(states)
        pred_options = {
            key: value
            for key, value in dict(selected=detached_rows, fixed=fixed_clean).items()
            if value is not None
        }
        prediction = self.training_prediction(states, points, draw.time, **pred_options)
        step_context = self._step_context(
            draw, states, points, loss_mask, corruption_mask, detached_rows
        )
        raw_loss = self._objective(objective, prediction, tokens, step_context)
        result = (
            raw_loss
            if isinstance(raw_loss, ObjectiveResult)
            else ObjectiveResult(raw_loss)
        )
        per_token = result.total
        weights = loss_mask.to(per_token)
        count = weights.sum()
        if count <= 0:
            raise ValueError("loss mask must include at least one target")
        if training:
            if isinstance(sampler, TimeSampler):
                surrogate = sampler.adaptation_loss(result, draw.density)
                if surrogate is not None:
                    per_token = per_token + surrogate[:, None] * weights
            self._observe(
                sampler,
                feedback_time,
                draw,
                points,
                prediction,
                tokens,
                ObjectiveResult(per_token, estimate=result.estimate, terms=result.terms),
                loss_mask,
                detached_rows,
                step,
            )
        total = (per_token * weights).sum()
        return {
            "loss": total / count,
            "loss_sum": total.detach(),
            "num_tokens": count.detach(),
        }

    def _synchronize_committed(self, states):
        for view, state in zip(self.views, states):
            observed_tokens = getattr(view.process, "observed_tokens", None)
            if observed_tokens is not None:
                tokens, committed = observed_tokens(state)
                states = tuple(
                    clamp(other, value, tokens, committed)
                    for other, value in zip(self.views, states)
                )
        return states
