"""Log-simplex states of a Dirichlet view, without learned neural parameters."""

import torch
from torch import nn
from torch.nn import functional as F

from .spec import RepresentationSpec

_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float64": torch.float64,
    "fp64": torch.float64,
}


class SimplexStateRepresentation(nn.Module):
    def __init__(self, vocab_size, state_dtype=None, state_precision="float32"):
        super().__init__()
        self.vocab_size = int(vocab_size)
        if state_dtype is None:
            if state_precision not in _DTYPES:
                raise ValueError("state_precision must be fp32/float32 or fp64/float64")
            state_dtype = _DTYPES[state_precision]
        self.state_dtype = state_dtype
        self.spec = RepresentationSpec("simplex", self.vocab_size, self.vocab_size, False)

    def encode(self, tokens):
        """Tokens: the Dirichlet process corrupts token ids directly."""
        return tokens

    def clean_state(self, tokens):
        """Log one-hot clean state, as ``DirichletProcess.encode``."""
        return F.one_hot(tokens, self.vocab_size).to(self.state_dtype).log()
