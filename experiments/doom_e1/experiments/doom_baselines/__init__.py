"""Goal-image-conditioned world models for Doom E1. No engine dependency at import time."""
from .common import Batch, Config, Inputs, Plan
from .injepa import InJepa
from .lewam import LeWAM
from .lewm import ActSWM, LeWM

MODELS = {"actswm": ActSWM, "lewm": LeWM, "lewam": LeWAM, "injepa": InJepa}

__all__ = ["ActSWM", "Batch", "Config", "InJepa", "Inputs", "LeWAM", "LeWM", "MODELS", "Plan"]
