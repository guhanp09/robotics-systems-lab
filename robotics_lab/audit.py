"""Independent checks over persisted canonical rows."""
import itertools
import math

import pyarrow.parquet as pq

from .common import digest


def finite_vector(values, dimension):
    return values is not None and len(values) == dimension and all(
        value is not None and math.isfinite(value) for value in values
    )


def inspect_rows(rows, registry):
    findings = {}
    stats = {name: {"row_count": 0, "episode_count": 0, "max_clock_error_ms": 0.0}
             for name in registry}
    seen_episodes = set()

    def note(code, row):
        findings.setdefault(code, {"code": code, "hits": 0,
                                   "first": f"{row['episode']}:{row['frame_index']}"})["hits"] += 1

    for episode, group in itertools.groupby(rows, key=lambda row: row["episode"]):
        previous_time = -math.inf
        origin = None
        for expected_frame, row in enumerate(group):
            if expected_frame == 0:
                if episode in seen_episodes:
                    note("fragmented-episode", row)
                seen_episodes.add(episode)
                origin = (row["embodiment"], row["source"])
                if row["embodiment"] in stats:
                    stats[row["embodiment"]]["episode_count"] += 1
            model = registry.get(row["embodiment"])
            if model is None:
                note("unknown-embodiment", row)
                continue
            kind = stats[row["embodiment"]]
            kind["row_count"] += 1
            if origin != (row["embodiment"], row["source"]):
                note("mixed-lineage", row)
            dimension = len(model["joint_names"])
            if not all(finite_vector(row[key], dimension) for key in ("position_rad", "command_rad")):
                note("joint-vector", row)
            if model["world_xy"]:
                if not finite_vector(row["world_xy_m"], 4):
                    note("world-frame", row)
            elif row["world_xy_m"] is not None:
                note("invalid-frame-claim", row)
            if row["sample_hz"] != model["sample_hz"]:
                note("sample-rate", row)
            if row["frame_index"] != expected_frame:
                note("frame-sequence", row)
            stamp = row["time_s"]
            if stamp is None or not math.isfinite(stamp):
                note("invalid-timestamp", row)
                continue
            clock_error = abs(stamp - expected_frame / model["sample_hz"])
            kind["max_clock_error_ms"] = max(kind["max_clock_error_ms"], clock_error * 1000)
            if stamp <= previous_time or clock_error > .0001:
                note("timestamp-grid", row)
            previous_time = stamp
    for kind in stats.values():
        kind["max_clock_error_ms"] = round(kind["max_clock_error_ms"], 7)
    return {"by_embodiment": stats, "issues": list(findings.values())}


def inspect_snapshot(path, registry, *, expected, sha256=None):
    actual = digest(path)
    result = inspect_rows(pq.read_table(path).to_pylist(), registry)
    result.update(sha256=actual, snapshot_bytes=path.stat().st_size)
    if sha256 is not None and sha256 != actual:
        result["issues"].append({"code": "snapshot-sha256", "hits": 1})
    for name, counts in expected.items():
        for key, value in counts.items():
            if result["by_embodiment"][name][key] != value:
                result["issues"].append({"code": "release-count", "hits": 1,
                                         "first": f"{name}/{key}"})
    return result
