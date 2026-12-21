"""The mjlab G1 with the compute backpack from the local G1 URDF."""

from dataclasses import replace
from xml.etree import ElementTree

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
from mjlab.entity import EntityCfg

from partymimic.g1.g1_constants import URDF_PATH
from partymimic.g1mj.g1mj_constants import SPEC as G1MJ_SPEC


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(G1MJ_SPEC.mjcf_path)
    root = ElementTree.parse(URDF_PATH).getroot()
    joint = root.find("./joint[@name='compute_backpack_joint'][@type='fixed']")
    if joint is None:
        raise ValueError(f"Missing compute_backpack_joint in {URDF_PATH}")
    link_name = joint.find("child").attrib["link"]
    link = root.find(f"./link[@name='{link_name}']")
    origin = joint.find("origin")
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    quat = np.empty(4)
    mujoco.mju_euler2Quat(quat, rpy, "XYZ")
    backpack = spec.body(joint.find("parent").attrib["link"]).add_body(
        name=link_name, pos=np.fromstring(origin.attrib["xyz"], sep=" "), quat=quat
    )
    size = np.fromstring(link.find("./collision/geometry/box").attrib["size"], sep=" ") / 2
    backpack.add_geom(
        name="compute_backpack_collision",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=size,
        mass=float(link.find("./inertial/mass").attrib["value"]),
        rgba=np.fromstring(link.find("./visual/material/color").attrib["rgba"], sep=" "),
    )
    return spec


def get_robot_cfg() -> EntityCfg:
    return replace(get_g1_robot_cfg(), spec_fn=get_spec)


SPEC = replace(G1MJ_SPEC, name="g1mj_backpack", robot_cfg=get_robot_cfg)
