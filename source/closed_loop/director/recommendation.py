"""Outcomes from first-frame scenario selection."""


class RecommendationSkipped(RuntimeError):
    """The Director found no case with enough first-frame pressure."""
