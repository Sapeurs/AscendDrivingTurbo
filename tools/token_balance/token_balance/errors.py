"""Typed errors and CLI exit codes for token_balance.

Exit code contract (design v2, invariant 11):
    0 = success
    1 = configuration / schema validation failed
    2 = fatal media reading error
    3 = balancing / plan generation logic failure
    4 = verification did not pass
"""

from __future__ import annotations


class TokenBalanceError(Exception):
    """Base class for all tool errors carrying a CLI exit code."""

    exit_code = 1

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigError(TokenBalanceError):
    """Invalid configuration or schema mapping. Exit code 1."""

    exit_code = 1


class SchemaError(ConfigError):
    """Dataset does not match the configured schema."""


class MediaFatalError(TokenBalanceError):
    """Fatal media error (backend missing / all media unreadable). Exit code 2."""

    exit_code = 2


class BalanceError(TokenBalanceError):
    """Allocation logic failure (e.g. impossible plan). Exit code 3."""

    exit_code = 3


class VerifyError(TokenBalanceError):
    """Verification failed (plan incomplete, metrics out of bounds). Exit code 4."""

    exit_code = 4


__all__ = [
    "TokenBalanceError",
    "ConfigError",
    "SchemaError",
    "MediaFatalError",
    "BalanceError",
    "VerifyError",
]