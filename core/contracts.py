"""Explicit contract errors for structurally incompatible recipe combinations."""


class IncompatibleRecipeError(TypeError):
    """Raised when a recipe combines components whose contracts disagree.

    Subclasses ``TypeError`` so callers catching ``TypeError`` keep working,
    while contract audits (such as ``compatibility_table.py``) distinguish
    intentional recipe rejections from accidental runtime bugs.
    """


class IncompatibleRecipeValueError(IncompatibleRecipeError, ValueError):
    """Incompatible recipe option/setting (matches both ValueError and IncompatibleRecipeError)."""
