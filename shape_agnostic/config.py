"""YAML loading with dotted command-line overrides (--set a.b.c=value)."""
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_WORLD_CONFIG = REPO / "configs" / "datagen.yaml"


def apply_overrides(d, overrides):
    for item in overrides or ():
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        node = d
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    return d


def load_world_config(path=None, overrides=()):
    d = yaml.safe_load(open(path or DEFAULT_WORLD_CONFIG))
    return apply_overrides(d, overrides)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO / p
