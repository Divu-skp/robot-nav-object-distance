"""Small helpers for loading the YAML configs that live in ``configs/``."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_DIR / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def classes() -> dict:
    """Return the class config: ``names`` (list), ``bdd_map`` and ``display`` (dicts)."""
    return load_yaml(CONFIG_DIR / "classes.yaml")


def class_names() -> list[str]:
    return list(classes()["names"])


def display_name(name: str) -> str:
    return classes().get("display", {}).get(name, name.replace("_", " ").title())
