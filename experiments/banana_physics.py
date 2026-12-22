"""Fixed-fruit physical scene for the banana guard experiment."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import banana_guard as g

ROBOT_BITS = (1, 2)
WORLD_BITS = (2, 1)
STEM_UP_M = 0.40
STEM_RADIUS_M = 0.0015
GRAVITY_M_S2 = -9.81
TIMESTEP_S = 0.002


def load_physical_model():
    asset = g.ASSET
    if isinstance(asset, str) and asset.lstrip().startswith("<"):
        root = ET.fromstring(asset)
    else:
        root = ET.parse(asset).getroot()

    # Make every robot geom collide with the added world fruit and table.
    for geom in root.findall(".//worldbody//body//geom"):
        geom.set("contype", str(ROBOT_BITS[0]))
        geom.set("conaffinity", str(ROBOT_BITS[1]))

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("gravity", f"0 0 {GRAVITY_M_S2}")
    option.set("timestep", str(TIMESTEP_S))

    root = g._decorate(root) or root
    tabletop = root.find('.//geom[@name="tabletop"]')
    if tabletop is not None:
        xyz = tabletop.get("pos").split()
        tabletop.set("pos", " ".join(xyz[:2] + ["0.055"]))

    world = root.find("worldbody")
    for geom in world.findall("geom"):
        geom.set("contype", str(WORLD_BITS[0]))
        geom.set("conaffinity", str(WORLD_BITS[1]))

    tip = np.asarray(g._banana_pts(), dtype=float)[-1]
    end = tip + np.array([0.0, 0.0, STEM_UP_M])
    ET.SubElement(
        world,
        "geom",
        name="banana_stem",
        type="capsule",
        fromto=" ".join(f"{value:.6f}" for value in np.r_[tip, end]),
        size=str(STEM_RADIUS_M),
        rgba="0.36 0.22 0.10 1",
        contype=str(WORLD_BITS[0]),
        conaffinity=str(WORLD_BITS[1]),
    )

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    info = {
        "fruit_fixed": True,
        "anchor": "banana_stem",
        "anchor_tip_m": tip.tolist(),
        "anchor_end_m": end.tolist(),
        "gravity_m_s2": GRAVITY_M_S2,
        "timestep_s": TIMESTEP_S,
    }
    return model, info
