"""Ingest physical ALOHA parquet and mixed-unit simulator exports into one schema."""
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .audit import inspect_snapshot, inspect_rows
from .common import CACHE, WEB_DATA, digest, json_file

ALOHA_REPO = "lerobot/aloha_static_tape"
ALOHA_REVISION = "92955878beb0da15eee5d4d869841577f87e903e"
ALOHA_ORIGIN = f"https://huggingface.co/datasets/{ALOHA_REPO}"
ALOHA_INPUTS = {
    "aloha-info.json": ("meta/info.json", "894bf85fce63b0b97daa98de46e1be0d0d5b9324b33ba4eab1c5425bac308f02"),
    "aloha.parquet": ("data/chunk-000/file-000.parquet", "ff4e1640f3ab7586863332f333dc9341e3cf86b919664c6be90110d37e0ad6d4"),
}
NAMES = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
ALOHA_JOINTS = [f"{arm}_{name}" for arm in ("left", "right") for name in NAMES]
ALOHA_INDICES = np.r_[0:6, 7:13]
EMBODIMENTS = {
    "aloha-static": {"joint_names": ALOHA_JOINTS, "sample_hz": 50, "evidence": "physical recording",
                     "world_xy": False, "clock": "episode-relative nominal sample time"},
    "bench-planar-2r": {"joint_names": ["left_shoulder", "left_elbow", "right_shoulder", "right_elbow"],
                        "sample_hz": 25, "evidence": "MuJoCo simulation",
                        "world_xy": True, "clock": "simulation time"},
}
WORLD_FROM_FIXTURE = np.array([[0., -1., .150], [1., 0., -.060], [0., 0., 1.]])
SCHEMA = pa.schema([
    ("episode", pa.string()), ("embodiment", pa.string()), ("source", pa.string()),
    ("frame_index", pa.int32()), ("time_s", pa.float64()), ("sample_hz", pa.int16()),
    ("position_rad", pa.list_(pa.float64())), ("command_rad", pa.list_(pa.float64())),
    ("world_xy_m", pa.list_(pa.float64())),
])


def fetch_aloha():
    CACHE.mkdir(exist_ok=True)
    for name, (remote, sha) in ALOHA_INPUTS.items():
        path = CACHE / name
        if path.exists() and digest(path) == sha:
            continue
        temporary = path.with_suffix(".download")
        with urlopen(f"{ALOHA_ORIGIN}/resolve/{ALOHA_REVISION}/{remote}", timeout=30) as response:
            temporary.write_bytes(response.read())
        if digest(temporary) != sha:
            raise ValueError(f"Checksum mismatch for {remote}")
        temporary.replace(path)
    return CACHE / "aloha.parquet"


def load_aloha(path: Path):
    source = pd.read_parquet(path, columns=["episode_index", "frame_index", "timestamp",
                                            "observation.state", "action"])
    return source.sort_values(["episode_index", "frame_index"], kind="stable")


def pose_to_world(point_mm):
    """Apply the declared fixture-to-world transform after converting millimetres."""
    homogeneous = np.c_[np.asarray(point_mm) / 1000.0, np.ones(len(point_mm))]
    return (homogeneous @ WORLD_FROM_FIXTURE.T)[:, :2]


def normalize_aloha(source):
    public = "lerobot-aloha-static-tape"
    for episode_idx, group in source.groupby("episode_index", sort=True):
        states = np.stack(group["observation.state"])[:, ALOHA_INDICES]
        actions = np.stack(group["action"])[:, ALOHA_INDICES]
        for index, stamp, q, command in zip(group.frame_index, group.timestamp, states, actions):
            yield {
                "episode": f"aloha/{episode_idx:03d}", "embodiment": "aloha-static",
                "source": public, "frame_index": int(index), "time_s": float(stamp),
                "sample_hz": 50, "position_rad": q.tolist(), "command_rad": command.tolist(),
                "world_xy_m": None,
            }


def encode_fixture_export(sim_runs, path: Path):
    """Write a second source format with explicit units and frame conventions."""
    frame_rotation = WORLD_FROM_FIXTURE[:2, :2]
    translation = WORLD_FROM_FIXTURE[:2, 2]
    with path.open("w", encoding="utf-8") as stream:
        for run in sim_runs:
            for index, values in enumerate(run["trace"]):
                world_xy = np.array([values[4:6], values[10:12]])
                fixture_mm = (world_xy - translation) @ frame_rotation * 1000
                raw = {
                    "episode": f"sim/{run['seed']:03d}", "frame_index": index,
                    "time_ms": index * 40, "fixture_xy_mm": fixture_mm.tolist(),
                    "position_deg": np.rad2deg(values[12:16]).tolist(),
                    "command_deg": np.rad2deg(values[16:20]).tolist(),
                }
                stream.write(json.dumps(raw, allow_nan=False, separators=(",", ":")) + "\n")


def normalize_fixture_export(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            raw = json.loads(line)
            row = {
                "episode": raw["episode"], "embodiment": "bench-planar-2r",
                "source": "mujoco-nominal-analytic", "frame_index": raw["frame_index"],
                "time_s": raw["time_ms"] / 1000.0, "sample_hz": 25,
                "position_rad": np.deg2rad(raw["position_deg"]).tolist(),
                "command_rad": np.deg2rad(raw["command_deg"]).tolist(),
                "world_xy_m": pose_to_world(raw["fixture_xy_mm"]).ravel().tolist(),
            }
            yield row, raw


def build_dataset():
    sim_path = WEB_DATA / "runs" / "nominal-analytic.json"
    sim_runs = json.loads(sim_path.read_text(encoding="utf-8"))
    physical = load_aloha(fetch_aloha())
    rows = list(normalize_aloha(physical))
    fixture_path = CACHE / "fixture-export.jsonl"
    encode_fixture_export(sim_runs, fixture_path)
    sample = []
    for row, raw in normalize_fixture_export(fixture_path):
        rows.append(row)
        if len(sample) < 12:
            sample.append({"raw": raw, "canonical": row})
    release = CACHE / "release"
    release.mkdir(parents=True, exist_ok=True)
    snapshot = release / "episodes.parquet"
    pending = release / "episodes.pending"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), pending, compression="zstd")
    expected = {
        "aloha-static": {"episode_count": 50, "row_count": 35000},
        "bench-planar-2r": {"episode_count": len(sim_runs),
                           "row_count": sum(len(run["trace"]) for run in sim_runs)},
    }
    audit = inspect_snapshot(pending, EMBODIMENTS, expected=expected)
    if audit["issues"]:
        raise ValueError(audit["issues"])
    pending.replace(snapshot)
    faults = {
        "clean": sample[0]["canonical"],
        "wrong-embodiment": {**sample[0]["canonical"], "embodiment": "unknown"},
        "short-joint-vector": {**sample[0]["canonical"], "position_rad": [0.]},
        "timestamp-gap": {**sample[4]["canonical"], "time_s": .174},
        "duplicate-frame": sample[3]["canonical"],
        "wrong-rate": {**sample[0]["canonical"], "sample_hz": 50},
        "missing-pose": {**sample[0]["canonical"], "world_xy_m": None},
    }
    fault_results = {}
    base_rows = [entry["canonical"] for entry in sample]
    for name, modified in faults.items():
        candidate = base_rows.copy()
        replace_index = 4 if name in ("timestamp-gap", "duplicate-frame") else 0
        candidate[replace_index] = modified
        fault_results[name] = inspect_rows(candidate, EMBODIMENTS)["issues"]
    manifest = {
        "schema_version": "1.0.0",
        "release_id": f"v1.0.0+{audit['sha256'][:12]}",
        "snapshot": snapshot.name,
        "registry": EMBODIMENTS,
        "sources": {
            "lerobot-aloha-static-tape": {"repo": ALOHA_REPO, "revision": ALOHA_REVISION,
                                         "url": f"{ALOHA_ORIGIN}/tree/{ALOHA_REVISION}",
                                         "license": "Apache-2.0", "inputs": ALOHA_INPUTS},
            "mujoco-nominal-analytic": {"file": "runs/nominal-analytic.json", "sha256": digest(sim_path),
                                         "fixture_sha256": digest(fixture_path)},
        },
        "audit": audit,
        "sample_records": sample,
        "world_from_fixture": WORLD_FROM_FIXTURE.tolist(),
        "fault_results": fault_results,
    }
    json_file(WEB_DATA / "release.json", manifest)
    return physical, manifest
