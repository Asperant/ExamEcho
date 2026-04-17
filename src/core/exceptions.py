"""Project-wide exception taxonomy for semantic and runtime error handling."""

from __future__ import annotations


class SemanticValidationError(ValueError):
    """Raised when content is structurally parseable but semantically invalid."""

