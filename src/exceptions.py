"""Custom exceptions for FraudSense AI pipeline."""


class FeatureValidationError(Exception):
    """Raised when input fails contract validation."""
    pass


class ThresholdNotConvergedError(Exception):
    """Raised when optimal threshold search fails to converge."""
    pass


class ModelLoadError(Exception):
    """Raised when model artifact cannot be loaded."""
    pass