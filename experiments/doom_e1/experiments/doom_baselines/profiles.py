"""Full Doom systems, with the earlier common CNN kept as an explicit control."""
from pathlib import Path

from . import Config, MODELS

# (embedding width, predictor heads)
PAPER = {"actswm": (192, 16), "lewm": (192, 16), "lewam": (192, 4), "injepa": (768, 16)}


def config_for(name, profile="paper", *, channels=3, dim=None):
    if profile == "common":
        return Config(channels=channels, dim=256 if dim is None else dim)
    width, heads = PAPER[name]
    if dim is not None and dim != width:
        raise ValueError(f"{name} uses a fixed width of {width} in the paper profile")
    return Config(channels=channels, dim=width, heads=heads, profile=profile)


def frozen_reference(name, cfg):
    if name == "injepa" and cfg.profile == "paper":
        from .vjepa import SHA256
        return {"vjepa_sha256": SHA256}
    return {}


def make_model(name, cfg, *, vjepa_weights: Path | None = None, **options):
    if cfg.profile == "paper":
        if (cfg.dim, cfg.heads) != PAPER[name]:
            raise ValueError(f"Incorrect width or number of heads for {name}")
        if name == "injepa":
            if not vjepa_weights:
                raise ValueError("InJepa needs --vjepa-weights for the frozen V-JEPA 2.1 ViT-B")
            from .spatial_injepa import SpatialInJepa
            from .vjepa import FrozenImageEncoder
            return SpatialInJepa(cfg, encoder=FrozenImageEncoder(vjepa_weights), **options)
    return MODELS[name](cfg, **options)
