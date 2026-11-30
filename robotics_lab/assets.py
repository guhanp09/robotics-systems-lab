"""Portable URDF geometry export and forward-kinematics parity preflight."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .common import ASSETS, WEB_DATA, digest, json_file
from .simulation import ARM_NAMES, BASE_Y, LINKS, SCENARIOS, TIP, number_list

POSTURES = ((0, 0), (.4, -.7), (-.22, 1.1), (1.42, -.9), (2.1, .92), (-2.12, -.65))


def geometry_urdf(spacing):
    robot = ET.Element("robot", name="dual_planar_geometry")
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", fusestatic="false", discardvisual="false")
    ET.SubElement(robot, "link", name="world")
    for name, side in zip(ARM_NAMES, (-1, 1)):
        parents = ("world", f"{name}_upper", f"{name}_lower")
        for i, (label, parent) in enumerate(zip(("upper", "lower", "tip"), parents)):
            child = f"{name}_{label}"
            link = ET.SubElement(robot, "link", name=child)
            inertial = ET.SubElement(link, "inertial")
            length = LINKS[min(i, 1)]
            center = (length / 2, 0, 0) if i < 2 else (0, 0, -.02)
            ET.SubElement(inertial, "origin", xyz=number_list(center))
            ET.SubElement(inertial, "mass", value=("0.20", "0.16", "0.018")[i])
            ET.SubElement(inertial, "inertia", ixx="0.0001", ixy="0", ixz="0",
                          iyy="0.0006", iyz="0", izz="0.0006")
            visual = ET.SubElement(link, "visual")
            ET.SubElement(visual, "origin", xyz=number_list(center),
                          rpy="0 1.570796326795 0" if i < 2 else "0 0 0")
            ET.SubElement(ET.SubElement(visual, "geometry"), "cylinder",
                          radius=str((.015, .012, TIP)[i]), length=str(length if i < 2 else .034))
            joint = ET.SubElement(robot, "joint", name=f"{name}_{('shoulder', 'elbow', 'tool')[i]}",
                                  type="revolute" if i < 2 else "fixed")
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=child)
            origin = (side * spacing, BASE_Y, .045) if i == 0 else (LINKS[i - 1], 0, 0)
            ET.SubElement(joint, "origin", xyz=number_list(origin), rpy="0 0 0")
            if i < 2:
                limit = (3.14, 2.95)[i]
                ET.SubElement(joint, "axis", xyz="0 0 1")
                ET.SubElement(joint, "limit", lower=str(-limit), upper=str(limit), effort="8", velocity="3")
    ET.indent(robot)
    return ET.tostring(robot, encoding="unicode") + "\n"


def compare_geometry(mjcf: Path, urdf: Path):
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    export = mujoco.MjModel.from_xml_path(str(urdf))
    measured = mujoco.MjData(model)
    exported = mujoco.MjData(export)
    joints = [f"{arm}_{joint}" for arm in ARM_NAMES for joint in ("shoulder", "elbow")]
    for name in joints:
        if not np.allclose(model.joint(name).axis, export.joint(name).axis):
            raise ValueError(f"Joint axis mismatch for {name}")
        if not np.allclose(model.joint(name).range, export.joint(name).range):
            raise ValueError(f"Joint limit mismatch for {name}")

    errors = []
    for posture in POSTURES:
        for idx, name in enumerate(joints):
            value = posture[idx % 2] * (-1 if idx >= 2 else 1)
            measured.joint(name).qpos[0] = value
            exported.joint(name).qpos[0] = value
        mujoco.mj_forward(model, measured)
        mujoco.mj_forward(export, exported)
        for arm in ARM_NAMES:
            for body in (f"{arm}_upper", f"{arm}_lower"):
                errors.append(float(np.linalg.norm(measured.body(body).xpos - exported.body(body).xpos)))
            tip = f"{arm}_tip"
            errors.append(float(np.linalg.norm(measured.site(tip).xpos - exported.body(tip).xpos)))
    return {"positions_compared": len(errors), "max_frame_error_m": max(errors)}


def build_asset_preflight():
    outputs = {}
    for case, scene in SCENARIOS.items():
        mjcf = ASSETS / f"{case}.xml"
        urdf = ASSETS / f"{case}.urdf"
        urdf.write_text(geometry_urdf(scene.half_spacing), encoding="utf-8")
        results = compare_geometry(mjcf, urdf)
        if results["max_frame_error_m"] > 1e-9:
            raise ValueError(f"Model geometry disagrees for {case}: {results}")
        outputs[case] = {**results, "mjcf_sha256": digest(mjcf), "urdf_sha256": digest(urdf)}
    json_file(WEB_DATA / "asset-preflight.json", outputs)
    return outputs
