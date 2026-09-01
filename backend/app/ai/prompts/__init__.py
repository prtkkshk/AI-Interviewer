"""Prompt loading.

Every prompt is a versioned file in this directory. No prompt text is ever written inline in
Python (.agents/rules/coding-standards.md). The version is recorded alongside any output the
prompt produces, so score history stays interpretable across prompt edits.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

PROMPT_DIR = Path(__file__).parent


@dataclass(frozen=True, slots=True)
class Prompt:
    name: str
    version: int
    temperature: float | None
    json: bool
    body: str
    max_tokens: int | None = None

    def render(self, **kwargs: str) -> str:
        return self.body.format(**kwargs)


@lru_cache
def load_prompt(name: str) -> Prompt:
    path = PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"No prompt template named {name!r} in {PROMPT_DIR}")

    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"Prompt {name!r} is missing YAML front-matter (name/version required)")

    _, front_matter, body = raw.split("---", 2)
    meta = yaml.safe_load(front_matter) or {}
    for required in ("name", "version"):
        if required not in meta:
            raise ValueError(f"Prompt {name!r} front-matter is missing {required!r}")

    return Prompt(
        name=str(meta["name"]),
        version=int(meta["version"]),
        temperature=meta.get("temperature"),
        json=bool(meta.get("json", False)),
        body=body.strip(),
        max_tokens=meta.get("max_tokens"),
    )
