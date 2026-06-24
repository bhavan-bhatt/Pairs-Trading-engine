"""Pairs trading engine exceptions."""


class PairsTradingError(Exception):
    """Base exception for pairs trading engine."""


class DataIntegrityError(PairsTradingError):
    """Raised when data fails quality checks."""


class NonMeanRevertingError(PairsTradingError):
    """Raised when OU calibration finds no mean reversion."""
