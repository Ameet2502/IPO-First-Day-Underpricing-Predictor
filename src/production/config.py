"""Settings and file locations for the production layer.

All thresholds live in configs/production.yaml so that a change to any of
them is a visible, reviewable diff rather than an edit buried in code.

File locations default to the repository. Set the environment variable
IPO_PRODUCTION_HOME to put the registry, logs and production reports
somewhere else (the tests do this so they never touch the real logs).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "production.yaml"
SPEC_PATH = REPO_ROOT / "configs" / "frozen_spec_v1.json"


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class Paths:
    home: Path

    @property
    def registry_dir(self) -> Path:
        return self.home / "models" / "registry"

    @property
    def registry_index(self) -> Path:
        return self.home / "models" / "registry.json"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def prediction_log(self) -> Path:
        return self.logs_dir / "predictions.jsonl"

    @property
    def outcome_log(self) -> Path:
        return self.logs_dir / "outcomes.jsonl"

    @property
    def governance_log(self) -> Path:
        return self.logs_dir / "governance.jsonl"

    @property
    def reports_dir(self) -> Path:
        return self.home / "reports" / "production"

    def ensure(self) -> "Paths":
        for d in (self.registry_dir, self.logs_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> Paths:
    home = os.environ.get("IPO_PRODUCTION_HOME")
    return Paths(Path(home) if home else REPO_ROOT).ensure()
