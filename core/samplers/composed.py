"""One fixed-length sampling loop for pure and parallel-view diffusion recipes."""

import torch
from core.contracts import IncompatibleRecipeValueError
from core.modifiers.hybrid.views import prior, clamp
from core.modifiers.self_conditioning.session import prediction_session
from .policies import AllPositions, TokenSelection, ReverseTransition, select_state
from . import requirements


class ComposedSampler:
    def __init__(
        self,
        steps=180,
        epsilon=1e-5,
        *,
        tokens=None,
        positions=None,
        transition=None,
        commitment="none",
        corrector=None,
        churn=None,
        final_denoise="greedy",
        final_prediction=None,
        synchronize_committed=False,
        require_completion=False,
        precision="float32",
        transition_prediction="sampling",
        prior_mode="schedule",
        grid_precision="float32",
    ):
        if int(steps) != steps or steps < 1 or not 0 <= epsilon < 1:
            raise ValueError("positive integer steps and epsilon in [0, 1) required")
        if commitment not in {"none", "freeze", "revise"}:
            raise ValueError("commitment must be none, freeze, or revise")
        if final_prediction is None:
            final_prediction = "greedy" if final_denoise == "greedy" else "sampling"
        if transition_prediction not in {"sampling", "greedy"}:
            raise ValueError("transition_prediction must be sampling or greedy")
        self.transition_prediction = transition_prediction
        if precision not in {"float32", "float64"}:
            raise ValueError("precision must be float32 or float64")
        if final_denoise == "reverse" and commitment != "none":
            raise ValueError("a terminal reverse transition requires commitment=none")
        if final_denoise not in {"greedy", "sample", "reverse", "state"} or final_prediction not in {
            "greedy",
            "sampling",
        }:
            raise ValueError("invalid terminal token selection or prediction pathway")
        if prior_mode not in {"schedule", "standard_normal"} or grid_precision not in {"float32", "float64"}:
            raise ValueError("invalid prior mode or grid precision")
        if final_denoise == "state" and (epsilon != 0 or commitment != "none"):
            raise ValueError("state decoding requires epsilon=0 and commitment=none")
        self.prior_mode, self.grid_dtype = prior_mode, getattr(torch, grid_precision)
        self.steps, self.epsilon = int(steps), float(epsilon)
        self.tokens = tokens if tokens is not None else TokenSelection("posterior")
        self.positions = positions if positions is not None else AllPositions()
        self.transition = transition if transition is not None else ReverseTransition()
        self.churn = churn
        self.corrector = corrector
        if corrector is not None and commitment != "none":
            raise ValueError("correctors currently require commitment=none")
        self.commitment = commitment
        self.final_denoise, self.final_prediction = final_denoise, final_prediction
        # float64 reproduces the standalone discrete samplers' probability math.
        self.precision = torch.float64 if precision == "float64" else torch.float32
        self.synchronize_committed = bool(synchronize_committed)
        self.require_completion = bool(require_completion)
        if self.tokens.mode == "posterior" and (
            self.transition.requires_tokens or commitment != "none"
        ):
            raise ValueError(
                "forward corruption and commitments require sample or greedy token selection"
            )

    def steps_for_nfe(self, nfe):
        """Largest complete predictor/corrector trajectory within a call budget."""
        nfe = requirements.integer_nfe(nfe)
        calls_per_step = 1 + (self.corrector.steps if self.corrector is not None else 0)
        steps = (int(nfe) - int(self.final_denoise != "state")) // calls_per_step  # Reserve terminal decoding.
        if steps < 1:
            raise ValueError(
                "NFE budget cannot fit a predictor/corrector step and decoding"
            )
        return steps

    def _reverse_to_clean(self, algo, states, prediction, points, time, generated):
        """One last native transition from the final grid time to time zero."""
        if len(algo.views) != 1 or states[0].is_floating_point():
            raise IncompatibleRecipeValueError(
                "a terminal reverse transition needs one discrete view"
            )
        view = algo.views[0]
        clean = algo.points(torch.zeros_like(time), corruption_mask=generated)
        return view.update(
            view.process,
            view.representation,
            states[0],
            prediction.to(self.precision).exp(),
            points[0],
            clean[0],
        )

    @torch.no_grad()
    def sample(self, algo, prompt_tokens, prompt_mask):
        from core.parameterizations.plug_in import PlugInParameterization
        from core.parameterizations.score import AbsorbingScoreParameterization

        requirements.views(algo, type(self).__name__)
        requirements.require(
            not getattr(algo, "supports_variable_length", False),
            "fixed-length sampling requires a separate policy for length edits",
        )
        requirements.require(
            hasattr(algo, "views") and callable(getattr(algo, "points", None)),
            "sampling requires the single-view/parallel-view algorithm interface",
        )
        predictor = getattr(algo, "predictor", None)
        requirements.require(
            not isinstance(predictor, AbsorbingScoreParameterization),
            "this sampler requires a token probability predictor; "
            "SEDD log scores need inference/sampler=analytic",
        )
        convert_plugin = isinstance(predictor, PlugInParameterization)
        if convert_plugin:
            requirements.require(
                predictor.can_convert_to_posterior(algo.views),
                "plug-in uniform estimates require a view that converts them to a "
                "clean-token posterior; use inference/sampler=uniform_ancestral or "
                "uniform_entropy_bounded",
            )
        self.transition.validate(algo.views, self.commitment)
        if self.churn is not None:
            self.churn.validate(algo.views, self.commitment)
        if self.corrector is not None:
            self.corrector.validate(algo.views)
        state_views = [i for i, v in enumerate(algo.views) if callable(getattr(v.process, "observed_tokens", None))]
        requirements.require(
            self.final_denoise != "state" or len(state_views) == 1,
            "state decoding requires exactly one absorbing token view",
        )
        algo = prediction_session(algo)
        batch = len(prompt_tokens)
        prompt_mask = prompt_mask.bool()
        generated = ~prompt_mask
        times = torch.linspace(
            1, self.epsilon, self.steps + 1, device=prompt_tokens.device, dtype=self.grid_dtype
        )
        # A transition may reshape the grid (Ψ loop); the step count, hence NFE, is fixed.
        warp = getattr(self.transition, "time_warp", None)
        if warp is not None:
            times = warp(algo, times, generated)
        points = algo.points(times[0].expand(batch), corruption_mask=generated)
        def initial(view, point):
            if self.prior_mode == "standard_normal":
                from core.processes.gaussian import GaussianProcess
                if isinstance(view.process, GaussianProcess):
                    clean = view.representation.encode(prompt_tokens)
                    return clamp(view, torch.randn_like(clean), prompt_tokens, prompt_mask)
            return prior(view, prompt_tokens, point, prompt_mask)
        states = tuple(initial(v, p) for v, p in zip(algo.views, points))
        committed = prompt_mask.clone()
        complete = ~generated.any(-1)
        output = prompt_tokens.clone()
        per_sample = torch.zeros(batch, dtype=torch.long, device=prompt_tokens.device)
        counts = []
        churn_counts = []
        nfe = 0
        last_committed_nfe = torch.zeros(batch, dtype=torch.long, device=prompt_tokens.device)
        source = points  # each step's destination is the next step's source
        for index in range(self.steps):
            churning = self.churn is not None and self.churn.probability(index, self.steps) > 0
            if self.churn is not None:
                states, committed, reopened = self.churn(
                    algo.views, states, source, output, committed, prompt_mask, index, self.steps
                )
                churn_counts.append(reopened.sum(-1).cpu().tolist())
                complete = complete & ~reopened.any(-1)
            if self.commitment != "none" and not churning:
                already_done = ~complete & committed.all(-1)
                per_sample[already_done] = last_committed_nfe[already_done]
                complete |= already_done
            active = (
                generated & ~committed if self.commitment == "freeze" else generated
            )
            if self.commitment != "none":
                active = active & ~complete[:, None]
                if not active.any():
                    if not churning:
                        break
                    next_time = times[index + 1].expand(batch)
                    source = algo.points(next_time, corruption_mask=generated)
                    continue
            time, next_time = times[index].expand(batch), times[index + 1].expand(batch)
            destination = algo.points(next_time, corruption_mask=generated)
            raw_logits = (
                algo.greedy_prediction(states, source, time)
                if self.transition_prediction == "greedy"
                else algo.sampling_prediction(states, source, time)
            )
            logits = (
                predictor.to_posterior(raw_logits, algo.views, states, source)
                if convert_plugin
                else raw_logits
            )
            probabilities = logits.to(self.precision).exp()
            native_probabilities = (
                raw_logits.to(self.precision).exp() if convert_plugin else None
            )
            selected = (
                self.positions(
                    probabilities, active, step=index, steps=self.steps, generated=generated
                )
                if getattr(self.positions, "scheduled", False)
                else self.positions(probabilities, active)
            )
            clean = self.tokens(logits, probabilities)
            next_output = (
                output if clean is None else torch.where(selected, clean, output)
            )
            next_committed = (
                committed | selected
                if self.commitment == "freeze"
                else prompt_mask | selected
                if self.commitment == "revise"
                else prompt_mask
            )
            released = committed & generated & ~selected & ~complete[:, None]
            updated = []
            # A transition may draw choices shared by all views once per step (Ψ).
            shared = (
                {
                    "step": self.transition.prepare(
                        algo.views,
                        logits,
                        probabilities,
                        source,
                        destination,
                        generated,
                        time=time,
                        next_time=next_time,
                    )
                }
                if callable(getattr(self.transition, "prepare", None))
                else {}
            )
            for view, state, pt, ps in zip(algo.views, states, source, destination):
                value = self.transition(
                    view,
                    state,
                    probabilities,
                    clean,
                    pt,
                    ps,
                    final_step=index == self.steps - 1,
                    generated=generated,
                    prompt_tokens=prompt_tokens,
                    released=released,
                    previous_tokens=output,
                    native_probabilities=native_probabilities,
                    **shared,
                )
                if self.commitment == "none":
                    value = select_state(selected, value, state)
                value = clamp(view, value, next_output, next_committed)
                if self.commitment != "none":
                    value = select_state(complete, state, value)
                updated.append(value)
            states = tuple(updated)
            if self.synchronize_committed:
                states = algo._synchronize_committed(states)
            nfe += 1
            if self.corrector is not None:
                for _ in range(self.corrector.steps):
                    posterior = (
                        algo.sampling_prediction(states, destination, next_time)
                        .float()
                        .exp()
                    )
                    states = tuple(
                        clamp(
                            view,
                            select_state(
                                selected,
                                self.corrector(view, state, posterior, point),
                                state,
                            ),
                            prompt_tokens,
                            prompt_mask,
                        )
                        for view, state, point in zip(algo.views, states, destination)
                    )
                    nfe += 1
            if self.commitment != "none":
                output = torch.where(complete[:, None], output, next_output)
                was_committed = committed.all(-1)
                committed = next_committed
                counts.append(selected.sum(-1).cpu().tolist())
                newly_committed = ~complete & committed.all(-1)
                # Record the step when a row most recently reached full commitment.
                last_committed_nfe[newly_committed & (~was_committed | selected.any(-1))] = nfe
                if not churning:
                    per_sample[newly_committed] = nfe
                    complete |= newly_committed
            source = destination
        if self.commitment != "none":
            already_done = ~complete & committed.all(-1)
            per_sample[already_done] = last_committed_nfe[already_done]
            complete |= already_done
        if self.final_denoise == "state":
            final_tokens, known = algo.views[state_views[0]].process.observed_tokens(states[state_views[0]])
            if not known.all():
                raise RuntimeError("terminal discrete state is not fully revealed")
            output = torch.where(prompt_mask, prompt_tokens, final_tokens)
            return output, {"nfe": nfe, "nfe_per_sample": [nfe] * batch}
        if self.commitment == "none" or not complete.all():
            if self.require_completion:
                raise RuntimeError("masked hybrid EB exhausted steps before completion")
            time = times[-1].expand(batch)
            points = algo.points(time, corruption_mask=generated)
            raw_prediction = (
                algo.greedy_prediction(states, points, time)
                if self.final_prediction == "greedy"
                else algo.sampling_prediction(states, points, time)
            )
            if self.final_denoise == "reverse":
                final_tokens = self._reverse_to_clean(
                    algo, states, raw_prediction, points, time, generated
                )
            else:
                prediction = (
                    predictor.to_posterior(raw_prediction, algo.views, states, points)
                    if convert_plugin
                    else raw_prediction
                )
                if self.final_denoise == "greedy":
                    final_tokens = prediction.argmax(-1)
                else:
                    final_tokens = torch.distributions.Categorical(logits=prediction).sample()
            nfe += 1
            if self.commitment == "none":
                output = final_tokens
                per_sample[:] = nfe
            else:
                output = torch.where(
                    complete[:, None] | committed, output, final_tokens
                )
                per_sample[~complete] = nfe
        output = torch.where(prompt_mask, prompt_tokens, output)
        info = dict(nfe=nfe, nfe_per_sample=per_sample.cpu().tolist())
        if self.churn is not None:
            info["uncommitted_per_step"] = churn_counts
        if self.commitment != "none":
            info.update(
                accepted_per_step=counts, completed_per_sample=complete.cpu().tolist()
            )
        return output, info
