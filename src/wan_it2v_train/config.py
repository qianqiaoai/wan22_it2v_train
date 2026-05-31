from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from omegaconf import OmegaConf


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict[str, Any]:
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(cfg, dict):
        raise TypeError(f"Config root must be a mapping: {path}")
    cfg = deepcopy(cfg)
    for item in overrides or []:
        key, value = _parse_override(item)
        set_by_dotted_key(cfg, key, value)
    return cfg


def _parse_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise ValueError(f"Override must be KEY=VALUE, got: {item}")
    key, raw_value = item.split("=", 1)
    # Parse the right-hand side as YAML instead of storing every CLI override
    # as a string. This keeps `--set training.max_steps=1` as int and
    # `--set training.save_final=false` as bool, matching normal YAML config.
    parsed = OmegaConf.to_container(OmegaConf.create(f"value: {raw_value}"), resolve=True)["value"]
    return key, parsed


def get_by_dotted_key(cfg: dict[str, Any], key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_by_dotted_key(cfg: dict[str, Any], key: str, value: Any) -> None:
    cur = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        nxt = cur.setdefault(part, {})
        if not isinstance(nxt, dict):
            raise TypeError(f"Cannot set nested key through non-mapping: {part}")
        cur = nxt
    cur[parts[-1]] = value


def require(cfg: dict[str, Any], key: str) -> Any:
    value = get_by_dotted_key(cfg, key)
    if value in (None, ""):
        raise ValueError(f"Missing required config value: {key}")
    return value
