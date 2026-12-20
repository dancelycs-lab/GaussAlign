"""Immutable settings for paired, one-at-a-time development diagnostics."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    rgb: float = 2.5
    fallback: int = 20
    cap: int = 500
    graph_steps: int = 29
    graph_width: float = .28
    scale_limit: float = 2.5
    inlier: float = .035
    vote_steps: int = 45
    vote_width: float = .32
    patch_attributes: bool = True
