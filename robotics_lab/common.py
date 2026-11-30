"""Disk formats shared by the reproducible build and browser demos."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "models"
WEB_DATA = ROOT / "docs" / "data"
CACHE = ROOT / ".cache"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_file(path: Path, payload, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True,
                         indent=None if compact else 2,
                         separators=(",", ":") if compact else None)
    path.write_text(encoded + "\n", encoding="utf-8")
