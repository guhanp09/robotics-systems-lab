"""Dual planar manipulators with two learned IK checkpoints and a common task protocol."""
from collections import deque
from dataclasses import dataclass
from itertools import product
import math

import mujoco
import numpy as np

from .common import ASSETS, WEB_DATA, digest, json_file

LINKS = (0.21, 0.22)
BASE_Y = -0.09
LIMIT = 0.026
PUCK = 0.026
TIP = 0.014
CONTROL_DT = 0.02
SUBSTEPS = 5
DURATION = 4.0
ARM_NAMES = ("left", "right")
SEEDS = tuple(range(110, 122))
POLICIES = ("analytic", "clone-small", "clone-full")


@dataclass(frozen=True)
class Scenario:
    half_spacing: float
    friction: float
    mass: float
    delay_steps: int
    label: str


SCENARIOS = {
    "nominal": Scenario(0.245, 0.22, 0.055, 0, "Nominal"),
    "wide": Scenario(0.320, 0.22, 0.055, 0, "Wide mounts"),
    "shift": Scenario(0.245, 0.09, 0.090, 5, "Low friction + 100 ms lag"),
}


def number_list(values):
    return " ".join(f"{float(value):.12g}" for value in values)


def bench_xml(scenario: Scenario) -> str:
    left, right = LINKS
    fragments, actuators = [], []
    for i, (name, side) in enumerate(zip(ARM_NAMES, (-1, 1))):
        color = "0.30 0.91 0.66 1" if i == 0 else "0.95 0.68 0.32 1"
        fragments.append(f"""
    <body name="{name}_upper" pos="{side * scenario.half_spacing} {BASE_Y} .045">
      <joint name="{name}_shoulder" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
      <geom type="capsule" fromto="0 0 0 {left} 0 0" size=".015" mass=".20"
            contype="0" conaffinity="0" rgba="{color}"/>
      <body name="{name}_lower" pos="{left} 0 0">
        <joint name="{name}_elbow" type="hinge" axis="0 0 1" range="-2.95 2.95"/>
        <geom type="capsule" fromto="0 0 0 {right} 0 0" size=".012" mass=".16"
              contype="0" conaffinity="0" rgba="{color}"/>
        <geom name="{name}_tip_geom" type="cylinder" pos="{right} 0 -.02"
              size="{TIP} .017" mass=".018" friction=".16 .002 .0001" rgba="{color}"/>
        <site name="{name}_tip" pos="{right} 0 0" size=".004"/>
      </body>
    </body>
    <body name="{name}_puck" pos="{side * 0.13} .072 .012">
      <freejoint name="{name}_free"/>
      <geom name="{name}_puck_geom" type="cylinder" size="{PUCK} .012"
            mass="{scenario.mass}" friction="{scenario.friction} .003 .0001" rgba="{color}"/>
    </body>""")
        for joint in ("shoulder", "elbow"):
            actuators.append(f'<position joint="{name}_{joint}" kp="240" kv="9" forcerange="-8 8"/>')
    return f"""<mujoco model="dual_planar_push">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{CONTROL_DT / SUBSTEPS}" integrator="implicitfast" iterations="45"/>
  <default>
    <joint damping=".08" armature=".008"/>
    <geom solref=".012 1"/>
  </default>
  <worldbody>
    <light pos="0 0 1.8"/>
    <geom name="table" type="plane" size="1 1 .1"
          friction="{scenario.friction} .003 .0001" rgba=".15 .19 .20 1"/>
{''.join(fragments).lstrip(chr(10))}
  </worldbody>
  <actuator>
    {chr(10).join(actuators)}
  </actuator>
</mujoco>
"""


def canonical_ik(xy: np.ndarray) -> np.ndarray:
    """Left-arm elbow-out solution. Clamp Cartesian targets to the reachable annulus."""
    x, y = np.asarray(xy).T
    a, b = LINKS
    r = np.clip(np.hypot(x, y), 0.045, a + b - 0.003)
    cosine = (r * r - a * a - b * b) / (2 * a * b)
    elbow = -np.arccos(np.clip(cosine, -1.0, 1.0))
    shoulder = np.arctan2(y, x) - np.arctan2(b * np.sin(elbow), a + b * np.cos(elbow))
    return np.stack((shoulder, elbow), axis=-1)


def powers(degree):
    return [(x, order - x) for order in range(degree + 1) for x in range(order + 1)]


def features(xy, exponents):
    x, y = ((np.asarray(xy) - [0.15, 0.20]) / [0.20, 0.20]).T
    return np.stack([x ** p * y ** q for p, q in exponents], axis=-1)


def train_checkpoints():
    """Supervised least squares on analytic IK demonstrations, with independent eval seeds."""
    rng = np.random.default_rng(3041)
    samples = rng.uniform((-0.01, 0.02), (0.32, 0.42), (11_000, 2))
    norms = np.linalg.norm(samples, axis=1)
    samples = samples[(0.06 < norms) & (norms < 0.427)]
    checkpoints = {}
    for name, count, degree in (("clone-small", 48, 2), ("clone-full", 6000, 6)):
        inputs = samples[:count]
        basis = powers(degree)
        design = features(inputs, basis)
        weights, _, _, _ = np.linalg.lstsq(design, canonical_ik(inputs), rcond=1e-8)
        checkpoints[name] = {
            "sample_count": count,
            "degree": degree,
            "teacher": "analytic two-link inverse kinematics",
            "weights": weights,
            "basis": basis,
        }
    return checkpoints


def joint_targets(target, base, arm, checkpoint):
    point = np.asarray(target) - base
    if arm == 1:
        point[0] *= -1
    if checkpoint is None:
        joints = canonical_ik(point)
    else:
        joints = features(point, checkpoint["basis"]) @ checkpoint["weights"]
    if arm == 1:
        joints = (np.pi - joints[0], -joints[1])
    return np.clip(joints, [-3.14, -2.95], [3.14, 2.95])


def norm_rows(values):
    return np.linalg.norm(values, axis=1)


def run_episode(model, scenario, seed, checkpoint):
    """Reset simulator state and record an identical finite-horizon test for each policy."""
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    starts = np.array([[-0.135, 0.093], [0.135, 0.093]]) + rng.uniform(-0.013, 0.013, (2, 2))
    goals = starts + rng.uniform([-0.022, 0.118], [0.022, 0.145], (2, 2))
    bases = np.array([[-scenario.half_spacing, BASE_Y], [scenario.half_spacing, BASE_Y]])
    elbow_body = [model.body(f"{arm}_lower").id for arm in ARM_NAMES]
    puck_body = [model.body(f"{arm}_puck").id for arm in ARM_NAMES]
    tip_sites = [model.site(f"{arm}_tip").id for arm in ARM_NAMES]
    tip_ids = [model.geom(f"{arm}_tip_geom").id for arm in ARM_NAMES]
    puck_ids = [model.geom(f"{arm}_puck_geom").id for arm in ARM_NAMES]
    addresses = [[model.joint(f"{arm}_{joint}").qposadr.item()
                  for joint in ("shoulder", "elbow")] for arm in ARM_NAMES]
    references = starts - [0.0, 0.072]

    for i, name in enumerate(ARM_NAMES):
        offset = model.joint(f"{name}_free").qposadr.item()
        data.qpos[offset:offset + 2] = starts[i]
        data.qpos[addresses[i]] = joint_targets(references[i], bases[i], i, None)
        data.ctrl[2*i:2*i + 2] = data.qpos[addresses[i]]
    mujoco.mj_forward(model, data)

    history = deque(maxlen=scenario.delay_steps + 1)
    states = []
    clearance = float("inf")
    contact_ticks = np.zeros(2, dtype=int)
    off_target_ticks = 0
    stop_reference = [None, None]
    directions = (goals - starts) / norm_rows(goals - starts)[:, None]
    settled = 0
    ticks = round(DURATION / CONTROL_DT)
    for tick in range(ticks + 1):
        pucks = data.xpos[puck_body, :2].copy()
        tips = data.site_xpos[tip_sites, :2].copy()
        errors = norm_rows(goals - pucks)
        clearance = min(clearance, float(np.linalg.norm(tips[0] - tips[1]) - 2 * TIP))
        if tick >= ticks - 24 and np.all(errors <= LIMIT):
            settled += 1
        if tick % 2 == 0:
            elbows = data.xpos[elbow_body, :2]
            joints = np.concatenate([data.qpos[joint_ids] for joint_ids in addresses])
            geometry = np.column_stack((elbows, tips, pucks)).ravel()
            states.append(np.round(np.concatenate((geometry, joints, data.ctrl)), 7).tolist())
        if tick == ticks:
            break

        history.append(pucks)
        observed = history[0]
        pairs = {frozenset(contact.geom) for contact in data.contact[:data.ncon]}
        for i in range(2):
            if frozenset((tip_ids[i], puck_ids[i])) in pairs:
                contact_ticks[i] += 1
        if any(frozenset((tip_ids[i], puck_ids[1-i])) in pairs for i in range(2)):
            off_target_ticks += 1

        for i in range(2):
            distance = np.linalg.norm(goals[i] - observed[i])
            past_goal = np.dot(goals[i] - observed[i], directions[i]) <= -0.005
            if tick >= 22 and (distance <= 0.013 or past_goal) and stop_reference[i] is None:
                stop_reference[i] = tips[i] - directions[i] * 0.034
            if stop_reference[i] is not None:
                target = stop_reference[i]
            elif tick < 22:
                target = starts[i] - directions[i] * 0.061
            else:
                # Steer toward the goal with a bounded lateral correction.
                longitudinal = directions[i]
                lateral = np.array([-longitudinal[1], longitudinal[0]])
                correction = np.clip(np.dot(goals[i] - observed[i], lateral) / .04, -.58, .58)
                direction = longitudinal + correction * lateral
                direction /= np.linalg.norm(direction)
                target = observed[i] - direction * (PUCK + TIP - 0.008)
            increment = target - references[i]
            fraction = min(1.0, 0.0034 / max(np.linalg.norm(increment), 1e-9))
            references[i] += increment * fraction
            data.ctrl[2*i:2*i + 2] = joint_targets(references[i], bases[i], i, checkpoint)
        mujoco.mj_step(model, data, nstep=SUBSTEPS)
        # mj_step integrates qpos after contact/position evaluation; refresh logged kinematics.
        mujoco.mj_forward(model, data)

    status = "success" if settled == 25 else ("no-contact" if min(contact_ticks) == 0 else "missed-target")
    return {
        "seed": seed,
        "success": status == "success",
        "outcome": status,
        "error_mm": np.round(errors * 1000, 2).tolist(),
        "clearance_mm": round(clearance * 1000, 2),
        "contact_ticks": contact_ticks.tolist(),
        "off_target_ticks": off_target_ticks,
        "goals": np.round(goals, 5).tolist(),
        "starts": np.round(starts, 5).tolist(),
        "trace": states,
    }


def wilson(successes, total):
    z = 1.959964
    p = successes / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(max(0., center - margin), 4), round(min(1., center + margin), 4)]


def workspace(scenario):
    """Sample a common tabletop grid against both annular workspaces and reach margin."""
    x, y = np.meshgrid(np.linspace(-.42, .42, 85), np.linspace(.02, .42, 41))
    dl = np.hypot(x + scenario.half_spacing, y - BASE_Y)
    dr = np.hypot(x - scenario.half_spacing, y - BASE_Y)
    shared = (.045 <= dl) & (dl <= sum(LINKS) - .003) & (.045 <= dr) & (dr <= sum(LINKS) - .003)
    return {"grid_points": int(x.size), "shared_points": int(shared.sum())}


def build_benchmark(seeds=SEEDS):
    checkpoints = train_checkpoints()
    checkpoint_path = ASSETS / "ik_checkpoints.json"
    json_file(checkpoint_path, {name: {**value, "weights": value["weights"].tolist()}
                                for name, value in checkpoints.items()})
    groups, episodes = [], {}
    for condition, scenario in SCENARIOS.items():
        xml = bench_xml(scenario)
        path = ASSETS / f"{condition}.xml"
        path.write_text(xml, encoding="utf-8")
        model = mujoco.MjModel.from_xml_string(xml)
        for policy in POLICIES:
            runs = []
            for seed in seeds:
                result = run_episode(model, scenario, seed, checkpoints.get(policy))
                trace = result.pop("trace")
                runs.append({**result, "trace": trace})
            successes = sum(row["success"] for row in runs)
            key = f"{condition}/{policy}"
            json_file(WEB_DATA / "runs" / f"{condition}-{policy}.json", runs, compact=True)
            episodes[key] = [{k: v for k, v in run.items() if k != "trace"} for run in runs]
            groups.append({
                "scenario": condition, "policy": policy, "runs": len(runs), "successes": successes,
                "success_ci95": wilson(successes, len(runs)),
                "median_worst_error_mm": round(float(np.median([max(r["error_mm"]) for r in runs])), 2),
                "minimum_clearance_mm": min(r["clearance_mm"] for r in runs),
                "scene_sha256": digest(path),
            })
    result = {
        "mujoco": mujoco.__version__, "physics_dt": CONTROL_DT / SUBSTEPS,
        "control_dt": CONTROL_DT, "replay_dt": 2 * CONTROL_DT, "duration": DURATION,
        "success_limit_mm": LIMIT * 1000, "settle_seconds": 0.48,
        "links_m": LINKS, "base_y_m": BASE_Y, "puck_radius_m": PUCK, "tip_radius_m": TIP,
        "seeds": list(seeds), "checkpoint_sha256": digest(checkpoint_path),
        "scenarios": {key: {**vars(s), **workspace(s)} for key, s in SCENARIOS.items()},
        "groups": groups, "episodes": episodes,
    }
    json_file(WEB_DATA / "benchmark.json", result)
    return result
