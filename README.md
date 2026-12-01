# Robotics Systems Lab

**Guhan Purushothaman** · Mechanical Engineering · M.Sc. Mathematics, IIT Madras

Independent engineering projects for robotic manipulation, from data ingestion and actuator-response identification to repeatable policy evaluation.

**[Open the interactive portfolio](https://guhanp09.github.io/robotics-systems-lab/)**

| Project | What to try | Result |
| --- | --- | --- |
| **Manipulation Bench** | [Replay a trial](https://guhanp09.github.io/robotics-systems-lab/benchmark/) and switch policies, seeds or mount spacing | **108** matched-seed MuJoCo rollouts; the larger learned IK checkpoint passed **11/12** nominal trials versus **5/12** for the small checkpoint and **11/12** for analytic IK |
| **Robot Dataset Release** | [Inject a timestamp, frame or schema fault](https://guhanp09.github.io/robotics-systems-lab/data-release/) and inspect a unit conversion | **36,212** canonical frames across **62** episodes; clean snapshot passed and all six injected faults were detected |
| **Arm System Identification** | [Inspect measured and fitted joint traces](https://guhanp09.github.io/robotics-systems-lab/system-id/) on an unseen episode | **1.62° → 0.37°** open-loop replay RMSE across twelve joints and ten held-out episodes from the public ALOHA hardware dataset |

[![MuJoCo dual-arm benchmark and robotics portfolio](docs/assets/portfolio-preview.png)](https://guhanp09.github.io/robotics-systems-lab/)

## Run the evidence pipeline

Use Python 3.12. A headless CPU run regenerates the assets, rollout data, release manifest and fitted response traces. It fetches only the pinned tabular ALOHA data and metadata, about 1.6 MB.

```bash
git clone https://github.com/guhanp09/robotics-systems-lab.git
cd robotics-systems-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m robotics_lab build
python -m robotics_lab audit
python -m unittest discover -s tests -v
python -m http.server 4179 --directory docs
```

Open `http://localhost:4179` for the local interface. The verification workflow repeats the build, independent snapshot audit and regression checks on Ubuntu.

## Design and results

### Manipulation Bench

Two planar arms push rigid disks to separate targets in MuJoCo. A shared Cartesian push controller uses either analytic two-link IK or a polynomial joint policy fitted to 48 or 6,000 teacher queries. All three policies run against identical seeds and target placements. The scenes vary mount spacing, contact settings and observation lag. Success requires both disks within 26 mm of their goals for the final 0.48 s. The report retains misses, Wilson intervals, per-arm final error, contact ticks and minimum tool clearance. Twelve trials per cell give a wide interval for success, and the analytic baseline remains competitive.

The mount study samples a shared tabletop grid using the arm reach annuli. A geometry preflight loads the MJCF scene and kinematic URDF in MuJoCo, verifies joint axes and limits, and compares 108 shoulder, elbow and tool frames across six postures per scene. Link collision and full bimanual grasp dynamics are outside this planar experiment. Isaac Sim execution and contact parity remain follow-up validation. The [NVIDIA MJCF importer](https://docs.isaacsim.omniverse.nvidia.com/latest/importer_exporter/import_mjcf.html) can ingest the scene for that follow-up.

[Simulation code](robotics_lab/simulation.py) · [Scene assets](models) · [Scored trials](docs/data/benchmark.json) · [Geometry preflight](docs/data/asset-preflight.json)

### Robot Dataset Release

The pipeline reads LeRobot's static ALOHA tape task and a mixed-unit JSONL fixture export generated from nominal MuJoCo runs. It registers joint layout, frame availability and native sampling rate, then converts the fixture telemetry to world metres, seconds and radians. It preserves the native 50 Hz and 25 Hz episode clocks. The evidence keeps ALOHA world positions unset because the selected source contains joint measurements.

A separate reader validates the persisted Parquet snapshot against the registry, frame sequence, clock grid and release composition. It verifies the saved hash on re-audit. The six fault cases exercise an unknown embodiment, a truncated joint vector, a timing gap, a repeated frame, an invalid rate and missing pose coordinates.

[Ingestion and registry](robotics_lab/episodes.py) · [Independent audit](robotics_lab/audit.py) · [Release manifest](docs/data/release.json)

### Arm System Identification

Estimate twelve independent first-order responses from ALOHA follower joint measurements and commanded positions. Fit gains and bias on episodes 0–34, select lags on 35–39 and evaluate 40–49. Each held-out run starts with its first encoder reading and uses only the recorded command stream to roll forward. The paired episode-bootstrap 95% interval for the RMSE reduction is 1.19° to 1.30°. The fit estimates an effective tracking response for the recorded task and control loop.

[Identification code](robotics_lab/identification.py) · [Joint parameters and metrics](docs/data/identification.json) · [ALOHA source and attribution](docs/data/ALOHA_ATTRIBUTION.md)

## Related engineering

[Low Altitude Guard](https://github.com/guhanp09/low-altitude-guard) models a C++17 sensor-supervised clearance loop across 684 simulation configurations. [PackBench](https://github.com/guhanp09/packbench) fits and cross-checks electrical response on separate public measurement runs.
