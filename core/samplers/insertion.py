"""Joint content updates and Poisson insertion on a shared dynamic sequence."""

import math
import torch
from core.modifiers.hybrid.views import clamp
from core.sequence_edits import SequenceEdit, gather_positions, valid_positions
from .policies import AllPositions, TokenSelection, select_state


class InsertionSampler:
    supports_variable_length = True

    def __init__(
        self,
        steps=180,
        epsilon=1e-3,
        max_length=512,
        overflow="error",
        final_denoise="sample",
        pad_token_id=0,
        count_scale=1.0,
        count_integration="finite",
        tokens=None,
        positions=None,
        commitment="none",
    ):
        if not isinstance(steps, int) or steps < 1 or not 0 < epsilon < 1:
            raise ValueError("positive steps and epsilon in (0, 1) required")
        if not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be positive")
        if overflow not in {"error", "truncate"} or final_denoise not in {
            "sample",
            "greedy",
        }:
            raise ValueError("unknown insertion overflow or final denoise policy")
        if not math.isfinite(count_scale) or count_scale < 0:
            raise ValueError("count_scale must be finite and nonnegative")
        if count_integration not in {"finite", "integrated_hazard"}:
            raise ValueError("count_integration must be finite or integrated_hazard")
        if commitment not in {"none", "freeze"}:
            raise ValueError("insertion commitment must be none or freeze")
        self.tokens = tokens if tokens is not None else TokenSelection("posterior")
        self.positions = positions if positions is not None else AllPositions()
        if commitment != "none" and self.tokens.mode == "posterior":
            raise ValueError("commitments require sample or greedy token selection")
        self.commitment = commitment
        self.count_integration = count_integration
        self.count_scale = float(count_scale)
        self.steps, self.epsilon, self.max_length = steps, epsilon, max_length
        self.overflow, self.final_denoise, self.pad_token_id = (
            overflow,
            final_denoise,
            pad_token_id,
        )

    def configure_special_tokens(self, *, pad_token_id=None, **kwargs):
        if pad_token_id is not None:
            self.pad_token_id = pad_token_id

    def _limit(self, counts, lengths, max_length=None):
        max_length = (
            self.max_length
            if max_length is None
            else min(self.max_length, int(max_length))
        )
        overflow = lengths + counts.sum(1) > max_length
        if overflow.any() and self.overflow == "error":
            raise RuntimeError(
                "insertion exceeds max_length; increase capacity or explicitly select overflow=truncate"
            )
        if overflow.any():
            counts = counts.clone()
            for row in overflow.nonzero().flatten().tolist():
                capacity = max_length - int(lengths[row])
                remaining = counts[row].clone()
                chosen = torch.zeros_like(remaining)
                for _ in range(capacity):
                    gap = torch.multinomial(remaining.float(), 1)
                    chosen[gap] += 1
                    remaining[gap] -= 1
                counts[row] = chosen
        return counts, overflow

    @torch.no_grad()
    def sample(self, algo, prompt_tokens, prompt_mask, *, editable_gaps=None):
        from . import requirements

        requirements.require(
            getattr(algo, "supports_variable_length", False),
            "InsertionSampler requires a variable-length assembly",
        )
        if (
            prompt_tokens.ndim != 2
            or prompt_tokens.shape != prompt_mask.shape
            or len(prompt_tokens) == 0
        ):
            raise ValueError(
                "prompt tensors must have matching nonempty batch dimensions"
            )
        protected = prompt_mask.bool()
        max_length = min(
            self.max_length, int(getattr(algo, "max_length", self.max_length))
        )
        compact = SequenceEdit.deletion(protected)
        lengths = compact.lengths
        if (lengths > max_length).any():
            raise ValueError("prompt exceeds max_length")
        anchors = compact.apply(prompt_tokens)
        fixed = compact.valid
        committed = fixed.clone()
        committed_tokens = anchors.clone()
        width = anchors.shape[1]
        if editable_gaps is None:
            # Existing placeholders specify editable spans, never target lengths.
            # If the caller supplies only a compact prompt, default to appending.
            preceding = protected.long().cumsum(1)
            hits = torch.zeros(
                (len(lengths), width + 1), dtype=torch.long, device=anchors.device
            )
            hits.scatter_add_(1, preceding, (~protected).long())
            allowed = hits > 0
            no_holes = ~allowed.any(1)
            allowed[no_holes, lengths[no_holes]] = True
        else:
            allowed = editable_gaps.bool()
            if allowed.shape != (len(lengths), width + 1):
                raise ValueError(
                    "editable_gaps must describe the compacted prompt gaps"
                )
        allowed = allowed & valid_positions(lengths + 1, width + 1)
        states = tuple(view.representation.clean_state(anchors) for view in algo.views)
        # Use valid clean padding states, including simplex/spherical domains.
        birth_times = torch.ones_like(anchors, dtype=torch.float32)
        feedback = None
        truncated = torch.zeros(len(lengths), dtype=torch.bool, device=anchors.device)
        inserted_total = torch.zeros_like(lengths)
        nfe = 0
        times = torch.linspace(1, self.epsilon, self.steps + 1, device=anchors.device)
        for source, destination in zip(times[:-1], times[1:]):
            t, s = source.expand(len(lengths)), destination.expand(len(lengths))
            points_t, points_s = algo.points(t), algo.points(s)
            valid = valid_positions(lengths, states[0].shape[1])
            prediction = algo.predict(states, points_t, t, valid, feedback=feedback)
            nfe += prediction.nfe
            posterior = prediction.tokens.float().exp()
            active = valid & ~committed if self.commitment == "freeze" else valid & ~fixed
            selected = self.positions(posterior, active)
            clean = (
                self.tokens(prediction.tokens, posterior)
                if posterior.shape[1] else anchors.clone()
            )
            if clean is not None:
                posterior = torch.nn.functional.one_hot(
                    clean, posterior.shape[-1]
                ).to(posterior)
            if self.commitment == "freeze":
                committed_tokens = torch.where(selected, clean, committed_tokens)
                committed = committed | selected
            updated = (
                states
                if states[0].shape[1] == 0
                else tuple(
                    clamp(
                        view,
                        (
                            law.update(view, state, posterior, pt, ps, birth_times)
                            if hasattr(law, "update")
                            else view.update(
                                view.process,
                                view.representation,
                                state,
                                posterior,
                                pt,
                                ps,
                            )
                        ),
                        anchors,
                        fixed,
                    )
                    for view, law, state, pt, ps in zip(
                        algo.views, algo.insertion, states, points_t, points_s
                    )
                )
            )
            # Reuse the same token/position policies as ComposedSampler. Under
            # freeze commitment, uncommitted positions keep their reverse update
            # while committed positions are clamped to their chosen clean token.
            updated = tuple(
                clamp(view, value, committed_tokens, committed)
                if self.commitment == "freeze"
                else clamp(view, select_state(selected, value, old), anchors, fixed)
                for view, value, old in zip(algo.views, updated, states)
            )
            integrated = algo.schedule.integrated_rate(t, s)
            # g predicts remaining tokens, not a constant intensity throughout
            # the interval. The finite conditional birth fraction is 1-exp(-H).
            fraction = (
                -torch.expm1(-integrated)
                if self.count_integration == "finite" else integrated
            )
            intensity = (
                self.count_scale
                * prediction.expected_counts
                * fraction[:, None]
            )
            if not torch.isfinite(intensity).all():
                raise RuntimeError("nonfinite insertion intensity")
            counts = torch.poisson(torch.where(allowed, intensity, 0)).long()
            counts, overflow = self._limit(counts, lengths, max_length)
            truncated |= overflow
            inserted_total += counts.sum(1)
            edit = SequenceEdit.insertion(lengths, counts)
            # Every birth gets its own random draw, including repeated births in
            # the same gap. q_s uses the DESTINATION global time, never birth age.
            birth_posterior = (
                gather_positions(prediction.gap_tokens.exp(), edit.gap)
                if prediction.gap_tokens is not None
                else posterior.new_full(
                    (*edit.gap.shape, algo.gap_head.vocab_size),
                    1 / algo.gap_head.vocab_size,
                )
            )
            new_states = []
            for view, law, old, ps in zip(
                algo.views, algo.insertion, updated, points_s
            ):
                moved = edit.apply(old)
                if edit.inserted.any():
                    births = law.initialize(view, birth_posterior, ps)
                    selector = edit.inserted.reshape(
                        *edit.inserted.shape, *([1] * (moved.ndim - 2))
                    )
                    moved = torch.where(selector, births, moved)
                # Padding must be a legal domain value even though attention and
                # losses ignore it (e.g. zero log-state is not a simplex point).
                zero_tokens = torch.zeros(
                    edit.source.shape, dtype=torch.long, device=anchors.device
                )
                padding = view.representation.clean_state(zero_tokens)
                selector = edit.valid.reshape(
                    *edit.valid.shape, *([1] * (moved.ndim - 2))
                )
                new_states.append(torch.where(selector, moved, padding))
            states = tuple(new_states)
            birth_times = torch.where(
                edit.inserted, s[:, None], edit.apply(birth_times, padding=1.0)
            )
            anchors, fixed = edit.apply(anchors), edit.apply(fixed)
            committed = edit.apply(committed)
            committed_tokens = edit.apply(committed_tokens)
            feedback = (
                None if prediction.feedback is None else edit.apply(prediction.feedback)
            )
            # A gap split by births inherits its edit permission. Protected
            # interiors remain closed, independent of shifting tensor indices.
            gap_sources = torch.where(
                edit.source >= 0, edit.source, edit.gap
            ).clamp_min(0)
            expanded = gather_positions(allowed, gap_sources)
            next_allowed = torch.zeros(
                (len(lengths), edit.source.shape[1] + 1),
                dtype=torch.bool,
                device=anchors.device,
            )
            next_allowed[:, :-1] = expanded & edit.valid
            next_allowed[
                torch.arange(len(lengths), device=anchors.device), edit.lengths
            ] = allowed[torch.arange(len(lengths), device=anchors.device), lengths]
            allowed, lengths = next_allowed, edit.lengths
            if algo.algorithm.synchronize_committed:
                states = algo.algorithm._synchronize_committed(states)
        time = times[-1].expand(len(lengths))
        valid = valid_positions(lengths, states[0].shape[1])
        prediction = algo.predict(
            states, algo.points(time), time, valid, feedback=feedback
        )
        nfe += prediction.nfe
        tokens = (
            prediction.tokens.argmax(-1)
            if self.final_denoise == "greedy" or prediction.tokens.shape[1] == 0
            else torch.distributions.Categorical(logits=prediction.tokens).sample()
        )
        tokens = torch.where(committed, committed_tokens, tokens)
        tokens = torch.where(fixed, anchors, tokens)
        tokens = torch.where(valid, tokens, self.pad_token_id)
        return tokens, {
            "nfe": nfe,
            "nfe_per_sample": [nfe] * len(lengths),
            "lengths": lengths.tolist(),
            "truncated": truncated.tolist(),
            "inserted_tokens": inserted_total.tolist(),
        }
