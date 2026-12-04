"""Independent choices for clean tokens, accepted positions, and noisy updates."""

import math
import torch
from core.contracts import IncompatibleRecipeError, IncompatibleRecipeValueError
from core.processes.absorbing import AbsorbingProcess
from core.processes.uniform import UniformProcess
from .entropy_bounded import select_prefix


class TokenSelection:
    def __init__(self, mode="sample", distribution="logits"):
        if mode not in {"posterior", "sample", "greedy"}:
            raise ValueError("token mode must be posterior, sample, or greedy")
        if distribution not in {"logits", "probabilities"}:
            raise ValueError("distribution must be logits or probabilities")
        self.mode, self.distribution = mode, distribution

    def __call__(self, logits, probabilities):
        if self.mode == "posterior":
            return None
        if self.mode == "greedy":
            return probabilities.argmax(-1)
        distribution = (
            torch.distributions.Categorical(logits=logits)
            if self.distribution == "logits"
            else torch.distributions.Categorical(probs=probabilities)
        )
        return distribution.sample()


class AllPositions:
    def __call__(self, probabilities, active):
        return active.clone()


class RandomPositions:
    """Accept up to count uniformly sampled active positions per example."""

    def __init__(self, count=1):
        if int(count) != count or count < 1:
            raise ValueError("random position count must be a positive integer")
        self.count = int(count)

    def __call__(self, probabilities, active):
        selected = torch.zeros_like(active)
        for row in range(len(active)):
            positions = active[row].nonzero(as_tuple=True)[0]
            order = torch.randperm(len(positions), device=active.device)
            selected[row, positions[order[: self.count]]] = True
        return selected


class ScheduledRandomPositions:
    """Anchor uniformly random positions on a schedule.

    After step ``k`` of ``S`` a fraction ``(k / S) ** power`` of each example's generated
    positions is selected (``power`` 1 is linear, as a masked process on a linear
    schedule; larger anchors later). With ``commitment="freeze"`` the selected positions
    are clamped to their clean state from then on, and the last step selects the rest.
    """

    scheduled = True  # Called with the step index, the step count and the generated mask.

    def __init__(self, power=1.0):
        if not math.isfinite(power) or power <= 0:
            raise ValueError("anchoring power must be finite and positive")
        self.power = float(power)

    def __call__(self, probabilities, active, *, step, steps, generated):
        total = generated.sum(-1)
        target = torch.floor(total * ((step + 1) / steps) ** self.power + 0.5).long()
        if step == steps - 1:
            target = total
        need = (target - (generated & ~active).sum(-1)).clamp_min(0)
        scores = torch.where(
            active,
            torch.rand(active.shape, device=active.device),
            torch.full_like(active, -1, dtype=torch.float),
        )
        rank = scores.argsort(-1, descending=True).argsort(-1)
        return active & (rank < need[:, None])


class EntropyPositions:
    def __init__(self, bound=0.1):
        if not math.isfinite(bound) or bound < 0:
            raise ValueError("entropy bound must be finite and nonnegative")
        self.bound = float(bound)

    def __call__(self, probabilities, active):
        entropy = -torch.special.xlogy(probabilities, probabilities).sum(-1)
        return select_prefix(entropy, active, self.bound)


def select_state(mask, yes, no):
    while mask.ndim < yes.ndim:
        mask = mask.unsqueeze(-1)
    return torch.where(mask, yes, no)


class ReverseTransition:
    """Use each view's configured reverse rule, with explicit noise choices."""

    requires_tokens = False

    def __init__(
        self,
        clean_estimate=False,
        noise="native",
        final_transition_noise=False,
        preserve_absorbing=False,
        renoise_released=False,
        score_temperature=1.0,
    ):
        if noise not in {"native", "zero"}:
            raise ValueError("reverse noise must be native or zero")
        self.clean_estimate = bool(clean_estimate)
        self.requires_tokens = self.clean_estimate
        self.noise = noise
        self.final_transition_noise = bool(final_transition_noise)
        self.preserve_absorbing = bool(preserve_absorbing)
        self.renoise_released = bool(renoise_released)
        from .hybrid_updates import GaussianPosteriorUpdate
        self.gaussian_update = GaussianPosteriorUpdate(score_temperature)
        self.score_temperature = float(score_temperature)

    def validate(self, views, commitment):
        if self.score_temperature != 1.0:
            from core.processes.gaussian import GaussianProcess
            from .hybrid_updates import GaussianPosteriorUpdate
            gaussian = [v for v in views if isinstance(v.process, GaussianProcess)]
            if not gaussian or any(type(v.update) is not GaussianPosteriorUpdate for v in gaussian):
                raise TypeError("score_temperature requires a Gaussian posterior reverse update")
        if (
            self.preserve_absorbing
            and commitment == "revise"
            and any(isinstance(v.process, AbsorbingProcess) for v in views)
        ):
            raise IncompatibleRecipeValueError(
                "Revisable EB cannot bypass absorbing posterior constraints"
            )

    def __call__(
        self,
        view,
        state,
        probabilities,
        tokens,
        source,
        destination,
        *,
        final_step,
        generated,
        prompt_tokens,
        released,
        previous_tokens,
        native_probabilities=None,
    ):
        if self.clean_estimate:
            probabilities = torch.nn.functional.one_hot(
                tokens, probabilities.shape[-1]
            ).to(probabilities)
        elif (
            native_probabilities is not None
            and getattr(view.process, "prediction_kind", None) == "plug_in"
        ):
            probabilities = native_probabilities
        noise = (
            torch.zeros_like(state)
            if self.noise == "zero"
            or (
                state.is_floating_point()
                and final_step
                and not self.final_transition_noise
            )
            else None
        )
        from core.processes.gaussian import GaussianProcess
        update = (self.gaussian_update if self.score_temperature != 1.0
                  and isinstance(view.process, GaussianProcess) else view.update)
        value = (
            state
            if self.preserve_absorbing and isinstance(view.process, AbsorbingProcess)
            else update(
                view.process,
                view.representation,
                state,
                probabilities,
                source,
                destination,
                noise=noise,
            )
        )
        if (
            self.renoise_released
            and not isinstance(view.process, UniformProcess)
            and released.any()
        ):
            noisy = view.process.corrupt_state(
                view.representation.encode(previous_tokens),
                destination.coefficients,
                released,
            )
            value = select_state(released, noisy, value)
        return value


class ForwardCorruption:
    """Draw each view's forward kernel from the shared sampled clean sequence."""

    requires_tokens = True

    def validate(self, views, commitment):
        for view in views:
            if not callable(getattr(view.process, "corrupt_state", None)):
                raise IncompatibleRecipeError(
                    "each view must expose a forward corrupt_state kernel"
                )

    def __call__(
        self,
        view,
        state,
        probabilities,
        tokens,
        source,
        destination,
        *,
        final_step,
        generated,
        prompt_tokens,
        released,
        previous_tokens,
        native_probabilities=None,
    ):
        del native_probabilities
        clean = torch.where(generated, tokens, prompt_tokens)
        encoded = view.representation.encode(clean)
        if isinstance(view.process, AbsorbingProcess):
            return view.process.corrupt_state(
                encoded, destination.coefficients, generated, use_proposal=False
            )
        return view.process.corrupt_state(encoded, destination.coefficients, generated)
