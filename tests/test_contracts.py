"""Regression checks for replay, geometry, the release gate, and fitted responses."""
import json
import unittest

import mujoco
import numpy as np

from robotics_lab.assets import compare_geometry
from robotics_lab.audit import inspect_snapshot
from robotics_lab.common import ASSETS, CACHE, WEB_DATA, digest
from robotics_lab.episodes import EMBODIMENTS, pose_to_world
from robotics_lab.identification import Response, choose_response, rollout
from robotics_lab.simulation import POLICIES, SCENARIOS, SEEDS, bench_xml, run_episode, wilson


class Contracts(unittest.TestCase):
    def load_json(self, name):
        return json.loads((WEB_DATA / name).read_text(encoding="utf-8"))

    def test_inverse_fixture_transform(self):
        np.testing.assert_allclose(pose_to_world([[100, 200], [0, 0]]),
                                   [[-.05, .04], [.15, -.06]], atol=1e-12)

    def test_benchmark_uses_identical_conditions_and_seeds(self):
        bench = self.load_json("benchmark.json")
        self.assertEqual(len(bench["groups"]), len(SCENARIOS) * len(POLICIES))
        for case in SCENARIOS:
            baseline = bench["episodes"][f"{case}/analytic"]
            for policy in POLICIES:
                trace = self.load_json(f"runs/{case}-{policy}.json")
                self.assertEqual(tuple(run["seed"] for run in trace), SEEDS)
                self.assertEqual([run["goals"] for run in trace], [run["goals"] for run in baseline])
                self.assertEqual([run["starts"] for run in trace], [run["starts"] for run in baseline])
                self.assertTrue(all(len(run["trace"][0]) == 20 for run in trace))

    def test_identical_reset_reproduces_trial(self):
        scene = SCENARIOS["nominal"]
        model = mujoco.MjModel.from_xml_string(bench_xml(scene))
        self.assertEqual(run_episode(model, scene, SEEDS[0], None),
                         run_episode(model, scene, SEEDS[0], None))

    def test_wilson_interval_has_bounds(self):
        self.assertEqual(wilson(0, 12)[0], 0)
        self.assertEqual(wilson(12, 12)[1], 1)

    def test_urdf_and_mjcf_joint_geometry(self):
        for name, artifact in self.load_json("asset-preflight.json").items():
            mjcf = ASSETS / f"{name}.xml"
            urdf = ASSETS / f"{name}.urdf"
            self.assertEqual(digest(mjcf), artifact["mjcf_sha256"])
            self.assertEqual(digest(urdf), artifact["urdf_sha256"])
            self.assertLess(compare_geometry(mjcf, urdf)["max_frame_error_m"], 1e-9)

    def test_audit_checks_reloaded_snapshot_and_hash(self):
        release = self.load_json("release.json")
        snapshot = CACHE / "release" / release["snapshot"]
        counts = {name: {k: row[k] for k in ("episode_count", "row_count")}
                  for name, row in release["audit"]["by_embodiment"].items()}
        correct = inspect_snapshot(snapshot, EMBODIMENTS, expected=counts, sha256=release["audit"]["sha256"])
        tampered = inspect_snapshot(snapshot, EMBODIMENTS, expected=counts, sha256="0" * 64)
        self.assertEqual(correct["issues"], [])
        self.assertEqual(tampered["issues"][0]["code"], "snapshot-sha256")

    def test_invalid_candidates_are_blocked(self):
        outcomes = self.load_json("release.json")["fault_results"]
        self.assertEqual(outcomes["clean"], [])
        expected = {
            "wrong-embodiment": "unknown-embodiment", "short-joint-vector": "joint-vector",
            "timestamp-gap": "timestamp-grid", "duplicate-frame": "frame-sequence",
            "wrong-rate": "sample-rate", "missing-pose": "world-frame",
        }
        for fault, check in expected.items():
            self.assertIn(check, [item["code"] for item in outcomes[fault]])

    def test_identification_recovers_synthetic_response(self):
        rng = np.random.default_rng(888)
        truth = Response(.22, .002, 3)
        runs = []
        for _ in range(5):
            command = rng.uniform(-.4, .8, 300)
            q = rollout(command, 0., truth)
            runs.append((q, command))
        estimate = choose_response(runs[:3], runs[3:])
        self.assertEqual(estimate.delay_samples, truth.delay_samples)
        self.assertAlmostEqual(estimate.alpha, truth.alpha, places=8)
        self.assertAlmostEqual(estimate.bias_rad_per_sample, truth.bias_rad_per_sample, places=8)

    def test_physical_split_and_held_out_improvement(self):
        summary = self.load_json("identification.json")
        fit, validation, test = (set(summary[key]) for key in
                                 ("fit_episodes", "validation_episodes", "test_episodes"))
        self.assertEqual(len(fit | validation | test), len(fit) + len(validation) + len(test))
        self.assertEqual(len(test), 10)
        self.assertEqual(len(summary["joints"]), 12)
        self.assertLess(summary["model_rmse_deg"], .5)
        self.assertGreater(summary["paired_improvement_ci_deg"][0], 0)


if __name__ == "__main__":
    unittest.main()
