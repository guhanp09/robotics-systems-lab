"""Regenerate all portfolio measurements and validate a persisted data release."""
import argparse
import json

from .assets import build_asset_preflight
from .audit import inspect_snapshot
from .common import CACHE, WEB_DATA
from .episodes import build_dataset
from .identification import build_identification
from .simulation import build_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "audit"))
    args = parser.parse_args()
    if args.command == "build":
        bench = build_benchmark()
        preflight = build_asset_preflight()
        data, release = build_dataset()
        fit = build_identification(data)
        print(json.dumps({
            "rollouts": sum(group["runs"] for group in bench["groups"]),
            "checkpoint_comparisons": [
                [g["scenario"], g["policy"], g["successes"], g["median_worst_error_mm"]]
                for g in bench["groups"]
            ],
            "positions_compared": sum(case["positions_compared"] for case in preflight.values()),
            "release": release["release_id"], "release_audit": release["audit"],
            "fit_rmse_deg": [fit["baseline_rmse_deg"], fit["model_rmse_deg"]],
            "paired_interval_deg": fit["paired_improvement_ci_deg"],
        }, indent=2))
    else:
        release = json.loads((WEB_DATA / "release.json").read_text(encoding="utf-8"))
        counts = {
            name: {k: item[k] for k in ("episode_count", "row_count")}
            for name, item in release["audit"]["by_embodiment"].items()
        }
        audit = inspect_snapshot(CACHE / "release" / release["snapshot"], release["registry"],
                                 expected=counts, sha256=release["audit"]["sha256"])
        print(json.dumps(audit, indent=2))
        if audit["issues"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
