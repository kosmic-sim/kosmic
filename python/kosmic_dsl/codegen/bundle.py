from __future__ import annotations

from pathlib import Path

from ..ir.stages import Simulation
from .headers import generate_headers


def emit_plugin_headers(sim: Simulation, output_dir: str | Path) -> Path:
    root = Path(output_dir)
    for rel, content in generate_headers(sim).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return root
