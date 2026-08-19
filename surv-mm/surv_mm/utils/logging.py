from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import yaml


def dump_config(config: Dict[str, Any], output_dir: Path, filename: str = "config.yaml") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True)
    return path


def dump_hashes(data_hashes: Dict[str, str], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "feature_hash.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(data_hashes, f, indent=2, ensure_ascii=False)
    return path


def make_run_dir(base_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = base_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
