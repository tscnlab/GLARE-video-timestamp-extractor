"""Extract displayed timestamps without inferring additional precision."""

__version__ = "0.1.0"


def extract_video(*args, **kwargs):
    """Export one video; lazily import extraction to keep parsing lightweight."""
    from .extraction import extract_video as implementation
    return implementation(*args, **kwargs)


def extract_inputs(*args, **kwargs):
    """Export files/folders using the same implementation as the command line."""
    from .batch import extract_inputs as implementation
    return implementation(*args, **kwargs)

