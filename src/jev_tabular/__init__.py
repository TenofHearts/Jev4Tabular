"""Jev zero-shot classification; importing this module does not require TabArena."""
from .backends.jev.classifier import JevClassifier

__all__ = ["JevClassifier"]
