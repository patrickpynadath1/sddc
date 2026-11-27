"""Exponential moving average of trainable parameters, keyed by parameter name."""

from collections.abc import Mapping

import torch


def _normalize_parameters(parameters):
    """Accept named_parameters(), a Mapping, or a positional iterable of Parameters."""
    if isinstance(parameters, Mapping):
        return True, [
            (name, parameter)
            for name, parameter in parameters.items()
            if parameter.requires_grad
        ]
    raw = list(parameters)
    if not raw:
        return True, []
    first = raw[0]
    if isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], str):
        return True, [
            (name, parameter) for name, parameter in raw if parameter.requires_grad
        ]
    return False, [
        (str(index), parameter)
        for index, parameter in enumerate(raw)
        if parameter.requires_grad
    ]


class ExponentialMovingAverage:
    """Maintains an exponential moving average of trainable parameters by name."""

    def __init__(self, parameters, decay, use_num_updates=True):
        if decay < 0.0 or decay > 1.0:
            raise ValueError("Decay must be between 0 and 1")
        self.decay = decay
        self.num_updates = 0 if use_num_updates else None
        _, items = _normalize_parameters(parameters)
        self.shadow_params = {
            name: parameter.clone().detach() for name, parameter in items
        }
        self._collected_stack = []

    @property
    def collected_params(self):
        return self._collected_stack[-1] if self._collected_stack else {}

    @collected_params.setter
    def collected_params(self, value):
        if not value:
            self._collected_stack.clear()
        elif self._collected_stack:
            self._collected_stack[-1] = value
        else:
            self._collected_stack.append(value)

    def _aligned_parameters(self, parameters):
        """Return ``(names, shadow_list, param_list)`` aligned to ``self.shadow_params``."""
        is_named, items = _normalize_parameters(parameters)
        if is_named and (items or not self.shadow_params):
            mapping = dict(items)
            if set(mapping) != set(self.shadow_params):
                missing = sorted(set(self.shadow_params) - set(mapping))
                unexpected = sorted(set(mapping) - set(self.shadow_params))
                raise ValueError(
                    f"EMA parameter name mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
                )
            names = list(self.shadow_params)
            aligned = [mapping[name] for name in names]
        else:
            if len(items) != len(self.shadow_params):
                raise ValueError(
                    f"EMA parameter count mismatch: expected {len(self.shadow_params)}, "
                    f"got {len(items)}"
                )
            names = list(self.shadow_params)
            aligned = [parameter for _, parameter in items]
        shadows = [self.shadow_params[name] for name in names]
        for name, shadow, parameter in zip(names, shadows, aligned):
            if shadow.shape != parameter.shape:
                raise ValueError(
                    f"EMA parameter shape mismatch for {name!r}: "
                    f"expected {tuple(shadow.shape)}, got {tuple(parameter.shape)}"
                )
        return names, shadows, aligned

    def move_shadow_params_to_device(self, device):
        self.shadow_params = {
            name: tensor.to(device) for name, tensor in self.shadow_params.items()
        }

    def update(self, parameters):
        decay = self.decay
        if self.num_updates is not None:
            self.num_updates += 1
            decay = min(decay, (1 + self.num_updates) / (10 + self.num_updates))
        one_minus_decay = 1.0 - decay
        with torch.no_grad():
            _, shadows, aligned = self._aligned_parameters(parameters)
            if not aligned:
                return
            # One fused update instead of two kernels per parameter.
            torch._foreach_lerp_(shadows, aligned, one_minus_decay)

    def copy_to(self, parameters):
        _, shadows, aligned = self._aligned_parameters(parameters)
        for shadow, parameter in zip(shadows, aligned):
            if parameter.requires_grad:
                parameter.data.copy_(shadow.data)

    def store(self, parameters):
        names, _, aligned = self._aligned_parameters(parameters)
        self._collected_stack.append(
            {name: parameter.detach().clone() for name, parameter in zip(names, aligned)}
        )

    def restore(self, parameters):
        names, _, aligned = self._aligned_parameters(parameters)
        if not self._collected_stack or set(self._collected_stack[-1]) != set(names):
            raise ValueError("EMA stored parameter mismatch")
        stored = self._collected_stack.pop()
        for name, parameter in zip(names, aligned):
            parameter.data.copy_(stored[name].data)

    def state_dict(self):
        return dict(
            decay=self.decay,
            num_updates=self.num_updates,
            shadow_params={
                name: parameter.detach().clone()
                for name, parameter in self.shadow_params.items()
            },
        )

    def load_state_dict(self, state_dict):
        # Preserve the configured decay rate; only restore step counter and shadows.
        self.num_updates = state_dict["num_updates"]
        shadow_params = state_dict["shadow_params"]
        if not isinstance(shadow_params, Mapping):
            raise ValueError(
                "EMA state_dict['shadow_params'] must be a name-keyed mapping; "
                "migrate legacy positional checkpoints offline before loading"
            )
        if set(shadow_params) != set(self.shadow_params):
            missing = sorted(set(self.shadow_params) - set(shadow_params))
            unexpected = sorted(set(shadow_params) - set(self.shadow_params))
            raise ValueError(
                f"EMA parameter name mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        loaded = {}
        for name, current in self.shadow_params.items():
            incoming = shadow_params[name]
            if incoming.shape != current.shape:
                raise ValueError(
                    f"EMA parameter shape mismatch for {name!r}: "
                    f"expected {tuple(current.shape)}, got {tuple(incoming.shape)}"
                )
            loaded[name] = incoming.detach().clone().to(device=current.device)
        self.shadow_params = loaded
