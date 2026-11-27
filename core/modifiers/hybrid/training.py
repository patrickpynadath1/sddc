"""Compatibility re-export; DiffusionAlgorithm lives in core/algorithms/diffusion.py."""

from core.algorithms.diffusion import DiffusionAlgorithm, detach_rows  # noqa: F401

HybridDiffusion = DiffusionAlgorithm
