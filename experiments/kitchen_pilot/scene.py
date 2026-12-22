"""Metric, bright, furnished kitchen table with five hanging banana proxies.

The five horizontal carousel centres are the same centres used by the earlier
``experiments/banana_kitchen_five.py`` pilot (radius 0.523 m, the five recorded
angles).  For this pilot the single-fruit proxy is rotated into a hanging
orientation and suspended from a stationary brass rack.  The proxies never move
and have no collision response; they are scored as fixed capsule surfaces.
"""
from __future__ import annotations

import hashlib
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

import banana_guard as guard  # noqa: E402
from banana_choice_gap import signed_surface_gap  # noqa: E402

FRUIT = np.asarray(guard.FRUIT, dtype=float)
CAROUSEL_ANGLES = np.asarray((0.32, 1.58, 2.84, 4.10, 5.36), dtype=float)
CAROUSEL_RADIUS_M = 0.523
START_OFFSET_M = 0.80
TABLE_TOP_Z_M = 0.42
BANANA_RADIUS_M = 0.0085
FLY_RADIUS_M = 0.0015
STEM_RADIUS_M = 0.0016
STEM_UP_M = 0.120
RACK_TOP_Z_M = FRUIT[2] + 0.058 + STEM_UP_M
_EYE_CAMERAS = ("eye_left", "eye_right")

# Rotate the old horizontal banana curve into a vertical hanging curve.
_ROT_X_NEG_90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def carousel_centers() -> np.ndarray:
    """Return the five stationary carousel centres in world metres."""
    offsets = CAROUSEL_RADIUS_M * np.column_stack(
        (np.cos(CAROUSEL_ANGLES), np.sin(CAROUSEL_ANGLES), np.zeros(len(CAROUSEL_ANGLES)))
    )
    return FRUIT.reshape(1, 3) + offsets


def hanging_points(center) -> np.ndarray:
    """Return the fixed banana-body centreline for one hanging proxy."""
    center = np.asarray(center, dtype=float).reshape(3)
    base = np.asarray(guard._banana_pts(), dtype=float) - FRUIT.reshape(1, 3)
    return center.reshape(1, 3) + base @ _ROT_X_NEG_90.T


def banana_surfaces() -> list[np.ndarray]:
    """Return the five fixed banana-body surfaces in metres."""
    return [hanging_points(center) for center in carousel_centers()]


def surface_sha256() -> str:
    digest = hashlib.sha256()
    for points in banana_surfaces():
        digest.update(np.ascontiguousarray(points, dtype="<f8").tobytes())
    return digest.hexdigest()


def start_pose() -> tuple[np.ndarray, float]:
    """Start just outside the carousel ring, facing the table centre (-X)."""
    return FRUIT + np.array([START_OFFSET_M, 0.0, 0.0]), math.pi


def scene_payload() -> dict:
    """Serializable scene definition used in trial metadata and audits."""
    return {
        "table_top_z_m": TABLE_TOP_Z_M,
        "carousel_radius_m": CAROUSEL_RADIUS_M,
        "carousel_angles_rad": CAROUSEL_ANGLES.tolist(),
        "banana_centers_xyz_m": carousel_centers().tolist(),
        "banana_surfaces_sha256": surface_sha256(),
        "banana_body_radius_m": BANANA_RADIUS_M,
        "fly_radius_m": FLY_RADIUS_M,
        "orientation": "hanging: old horizontal proxy rotated -90 deg about X and suspended from a fixed rack",
        "motion": "stationary; no joints, no collision response",
    }


def _fmt(values) -> str:
    return " ".join(f"{float(value):.9g}" for value in np.asarray(values).reshape(-1))


def _geom(parent, kind: str, name: str, *, size=None, pos=None, fromto=None,
          rgba=None, material=None, contype="0", conaffinity="0", group="0",
          emission=None) -> ET.Element:
    attributes = {"name": name, "type": kind, "contype": contype,
                  "conaffinity": conaffinity, "group": group}
    if size is not None:
        attributes["size"] = _fmt(size)
    if pos is not None:
        attributes["pos"] = _fmt(pos)
    if fromto is not None:
        attributes["fromto"] = _fmt(fromto)
    if material is not None:
        attributes["material"] = material
    if rgba is not None:
        attributes["rgba"] = _fmt(rgba)
    if emission is not None:
        attributes["emission"] = _fmt(emission)
    return ET.SubElement(parent, "geom", **attributes)


def _box(parent, name: str, size, pos, material: str, *, group="0") -> ET.Element:
    return _geom(parent, "box", name, size=size, pos=pos, material=material, group=group)


def _capsule(parent, name: str, a, b, radius: float, material: str, *, group="0") -> ET.Element:
    return _geom(parent, "capsule", name, fromto=np.r_[a, b], size=[radius], material=material, group=group)


def _add_light(world, name: str, pos, direction, diffuse, ambient, *, directional=True) -> None:
    ET.SubElement(
        world,
        "light",
        name=name,
        pos=_fmt(pos),
        dir=_fmt(direction),
        directional="true" if directional else "false",
        diffuse=_fmt(diffuse),
        ambient=_fmt(ambient),
        specular="0.08 0.08 0.08",
    )


def _add_furniture(world) -> None:
    # Room shell: warm cream walls, pale wood floor, bright window wall.
    _geom(world, "plane", "floor", size=[3.0, 3.0, 0.02], pos=[0.0, 0.0, 0.0],
          material="floor")
    _box(world, "back_wall", [0.04, 1.75, 1.20], [-1.62, -0.06, 1.20], "wall")
    _box(world, "left_wall", [1.55, 0.04, 1.20], [0.0, -1.38, 1.20], "wall")
    _box(world, "right_wall", [1.55, 0.04, 1.20], [0.0, 1.30, 1.20], "wall")
    _box(world, "ceiling", [1.62, 1.55, 0.03], [0.0, -0.06, 2.34], "ceiling")

    # A large bright window on the back wall.
    _box(world, "window", [0.02, 0.62, 0.45], [-1.565, -0.10, 1.48], "window")
    for offset in (-0.64, 0.44):
        _box(world, f"window_frame_y_{offset:+.2f}".replace(".", "_"),
             [0.035, 0.035, 0.52], [-1.575, offset, 1.48], "frame")
    for offset in (1.02, 1.94):
        _box(world, f"window_frame_z_{offset:.2f}".replace(".", "_"),
             [0.035, 0.66, 0.035], [-1.575, -0.10, offset], "frame")
    _box(world, "window_mullion", [0.035, 0.025, 0.50], [-1.575, -0.10, 1.48], "frame")

    # Back counter run with cabinets and a quartz worktop.
    _box(world, "counter_base", [0.23, 0.98, 0.44], [-1.18, -0.06, 0.45], "cabinet")
    _box(world, "counter_top", [0.27, 1.03, 0.035], [-1.18, -0.06, 0.915], "quartz")
    _box(world, "backsplash", [0.025, 1.00, 0.30], [-1.39, -0.06, 1.18], "tile")
    for index, y in enumerate((-0.72, -0.38, -0.04, 0.30, 0.64)):
        _box(world, f"counter_door_{index}", [0.012, 0.16, 0.34],
             [-0.945, y, 0.47], "cabinet_dark")
        _box(world, f"counter_pull_{index}", [0.020, 0.045, 0.012],
             [-0.928, y, 0.61], "brass")
    for index, y in enumerate((-0.42, 0.06, 0.54)):
        _box(world, f"upper_cabinet_{index}", [0.17, 0.27, 0.26],
             [-1.39, y, 1.52], "cabinet")
        _box(world, f"upper_pull_{index}", [0.020, 0.035, 0.012],
             [-1.294, y, 1.44], "brass")

    # Fridge, cooktop, sink, and a few bright utensils.
    _box(world, "fridge", [0.30, 0.34, 0.98], [-1.18, 0.83, 0.98], "steel")
    _box(world, "fridge_split", [0.315, 0.345, 0.012], [-1.18, 0.83, 1.22], "steel_dark")
    _box(world, "fridge_handle_upper", [0.035, 0.022, 0.11], [-0.862, 0.83, 1.55], "brass")
    _box(world, "fridge_handle_lower", [0.035, 0.022, 0.11], [-0.862, 0.83, 1.02], "brass")
    _box(world, "cooktop", [0.20, 0.27, 0.018], [-1.18, -0.58, 0.942], "steel_dark")
    for index, (yy, xx) in enumerate(((-0.68, -1.24), (-0.68, -1.12), (-0.48, -1.24), (-0.48, -1.12))):
        _geom(world, "cylinder", f"burner_{index}", size=[0.048, 0.006],
              pos=[xx, yy, 0.958], material="burner")
    _box(world, "sink_basin", [0.16, 0.20, 0.022], [-1.18, 0.18, 0.945], "steel_dark")
    _geom(world, "capsule", "sink_faucet",
          fromto=[-1.23, 0.18, 0.955, -1.23, 0.18, 1.12], size=[0.009], material="brass")
    _geom(world, "capsule", "sink_spout",
          fromto=[-1.23, 0.18, 1.12, -1.12, 0.18, 1.10], size=[0.008], material="brass")
    _geom(world, "cylinder", "kettle", size=[0.065, 0.09], pos=[-1.17, 0.48, 1.02],
          material="steel")

    # Warm pendant lamps over the table.
    for index, y in enumerate((-0.40, 0.20)):
        _geom(world, "capsule", f"lamp_cord_{index}",
              fromto=[FRUIT[0] + 0.18, y, 2.28, FRUIT[0] + 0.18, y, 1.72],
              size=[0.004], material="steel_dark")
        _geom(world, "sphere", f"lamp_shade_{index}", size=[0.075],
              pos=[FRUIT[0] + 0.18, y, 1.68], material="lamp")
        _geom(world, "sphere", f"lamp_bulb_{index}", size=[0.038],
              pos=[FRUIT[0] + 0.18, y, 1.64], material="lamp_bright")

    # Bright breakfast table, just below the hanging fruit.
    _box(world, "table_top", [0.75, 0.62, 0.030], [FRUIT[0], FRUIT[1], TABLE_TOP_Z_M - 0.015], "quartz")
    _box(world, "table_apron_x", [0.67, 0.55, 0.035], [FRUIT[0], FRUIT[1], TABLE_TOP_Z_M - 0.065], "wood")
    for index, (dx, dy) in enumerate(((-0.66, -0.53), (-0.66, 0.53), (0.66, -0.53), (0.66, 0.53))):
        _box(world, f"table_leg_{index}", [0.028, 0.028, TABLE_TOP_Z_M / 2.0 - 0.02],
             [FRUIT[0] + dx, FRUIT[1] + dy, TABLE_TOP_Z_M / 2.0 - 0.02], "wood_dark")
    _box(world, "table_runner", [0.50, 0.30, 0.004],
         [FRUIT[0], FRUIT[1], TABLE_TOP_Z_M + 0.002], "runner")
    _geom(world, "cylinder", "fruit_bowl", size=[0.105, 0.045],
          pos=[FRUIT[0] - 0.34, FRUIT[1] + 0.23, TABLE_TOP_Z_M + 0.046], material="ceramic")

    # Two simple stools keep the table readable as furnished kitchen furniture.
    for index, y in enumerate((-0.82, 0.69)):
        _geom(world, "cylinder", f"stool_seat_{index}", size=[0.14, 0.022],
              pos=[FRUIT[0] + 0.18, y, 0.30], material="wood")
        for leg_index, (dx, dy) in enumerate(((-0.08, -0.08), (-0.08, 0.08), (0.08, -0.08), (0.08, 0.08))):
            _geom(world, "capsule", f"stool_leg_{index}_{leg_index}",
                  fromto=[FRUIT[0] + 0.18 + dx, y + dy, 0.0,
                          FRUIT[0] + 0.18 + dx, y + dy, 0.28],
                  size=[0.012], material="wood_dark")


def _add_carousel(world) -> None:
    centers = carousel_centers()
    rack_top = np.array([FRUIT[0], FRUIT[1], RACK_TOP_Z_M])
    _geom(world, "capsule", "rack_post",
          fromto=[FRUIT[0], FRUIT[1], TABLE_TOP_Z_M, *rack_top], size=[0.013], material="brass")
    _geom(world, "sphere", "rack_finial", size=[0.024], pos=rack_top, material="brass")
    for index, (center, points) in enumerate(zip(centers, banana_surfaces())):
        top = points[0]
        stem_top = top + np.array([0.0, 0.0, STEM_UP_M])
        _capsule(world, f"rack_arm_{index}", rack_top, stem_top, 0.0045, "brass")
        _capsule(world, f"banana_stem_{index}", top, stem_top, STEM_RADIUS_M, "stem")
        _geom(world, "sphere", f"banana_crown_{index}", size=[0.0065], pos=top, material="stem")
        for segment in range(len(points) - 1):
            _capsule(world, f"banana_{index}_{segment}", points[segment], points[segment + 1],
                     BANANA_RADIUS_M, "banana")
        # A subtle ring under each bunch makes the stationary proxy centre legible.
        _geom(world, "cylinder", f"bunch_ring_{index}", size=[0.020, 0.0025],
              pos=center + np.array([0.0, 0.0, 0.064]), material="brass")


def _add_visual_fly(world, start) -> None:
    body = ET.SubElement(world, "body", name="visual_fly", mocap="true", pos=_fmt(start))
    _geom(body, "sphere", "visual_fly_body", size=[0.0040], pos=[0.0, 0.0, 0.0],
          rgba=[0.78, 0.36, 0.08, 1.0], group="1")
    _geom(body, "sphere", "visual_fly_thorax", size=[0.0028], pos=[-0.0035, 0.0, 0.0008],
          rgba=[0.55, 0.24, 0.06, 1.0], group="1")
    for side in (-1, 1):
        _geom(body, "box", f"visual_fly_wing_{side}", size=[0.0040, 0.0028, 0.0003],
              pos=[-0.001, 0.0038 * side, 0.0020], rgba=[0.84, 0.91, 1.0, 0.85], group="1")


def scene_xml(include_visual_fly: bool = False) -> str:
    """Build the metric MuJoCo XML used by the eye scene and the movie."""
    root = ET.Element("mujoco", model="kitchen_pilot")
    root.set("model", "kitchen_pilot")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", gravity="0 0 0", timestep="0.002")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient",
                  rgb1="0.88 0.93 0.98", rgb2="0.99 0.96 0.88", width="512", height="3072")
    ET.SubElement(asset, "texture", name="floor_tex", type="2d", builtin="checker",
                  rgb1="0.80 0.69 0.54", rgb2="0.72 0.61 0.47", width="512", height="512")
    materials = {
        "floor": {"texture": "floor_tex", "rgba": "0.84 0.75 0.61 1", "specular": "0.10", "shininess": "0.10"},
        "wall": {"rgba": "0.91 0.87 0.78 1", "specular": "0.04"},
        "ceiling": {"rgba": "0.97 0.96 0.92 1", "specular": "0.03"},
        "window": {"rgba": "0.68 0.83 0.97 1", "emission": "0.55", "specular": "0.30"},
        "frame": {"rgba": "0.96 0.94 0.88 1", "specular": "0.25"},
        "quartz": {"rgba": "0.97 0.95 0.89 1", "specular": "0.45", "shininess": "0.55"},
        "tile": {"rgba": "0.90 0.85 0.75 1", "specular": "0.28"},
        "cabinet": {"rgba": "0.42 0.53 0.46 1", "specular": "0.16"},
        "cabinet_dark": {"rgba": "0.33 0.43 0.38 1", "specular": "0.14"},
        "wood": {"rgba": "0.64 0.44 0.28 1", "specular": "0.16"},
        "wood_dark": {"rgba": "0.43 0.29 0.18 1", "specular": "0.12"},
        "runner": {"rgba": "0.92 0.83 0.70 1", "specular": "0.06"},
        "ceramic": {"rgba": "0.94 0.88 0.76 1", "specular": "0.35"},
        "steel": {"rgba": "0.70 0.74 0.75 1", "specular": "0.55", "shininess": "0.65"},
        "steel_dark": {"rgba": "0.39 0.42 0.43 1", "specular": "0.45"},
        "burner": {"rgba": "0.20 0.21 0.21 1", "specular": "0.30"},
        "brass": {"rgba": "0.70 0.53 0.30 1", "specular": "0.55", "shininess": "0.60"},
        "banana": {"rgba": "0.94 0.78 0.17 1", "specular": "0.28", "shininess": "0.30"},
        "stem": {"rgba": "0.42 0.35 0.18 1", "specular": "0.10"},
        "lamp": {"rgba": "0.86 0.75 0.52 1", "emission": "0.50", "specular": "0.20"},
        "lamp_bright": {"rgba": "1.00 0.96 0.82 1", "emission": "1.00"},
    }
    for name, attributes in materials.items():
        ET.SubElement(asset, "material", name=name, **attributes)

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="1280")
    ET.SubElement(visual, "headlight", ambient="0.52 0.52 0.50",
                  diffuse="0.78 0.78 0.74", specular="0.08 0.08 0.08")
    ET.SubElement(visual, "quality", shadowsize="2048")
    ET.SubElement(visual, "map", znear="0.001", zfar="12")

    world = ET.SubElement(root, "worldbody")
    _add_light(world, "key_light", [1.4, -0.8, 2.6], [-0.55, 0.35, -1.0],
               [0.92, 0.90, 0.84], [0.35, 0.35, 0.35])
    _add_light(world, "window_light", [-1.35, -0.10, 1.55], [1.0, 0.0, -0.18],
               [0.70, 0.80, 0.92], [0.22, 0.24, 0.26])
    _add_light(world, "fill_light", [0.2, 1.1, 2.1], [0.0, -0.35, -1.0],
               [0.55, 0.52, 0.46], [0.30, 0.30, 0.28])

    _add_furniture(world)
    _add_carousel(world)

    start, _yaw = start_pose()
    if include_visual_fly:
        _add_visual_fly(world, start)

    for side in ("left", "right"):
        ET.SubElement(world, "camera", name=f"eye_{side}", pos="0 0 0",
                      quat="1 0 0 0", fovy="80", resolution="160 120")

    return ET.tostring(root, encoding="unicode")


def build_model(include_visual_fly: bool = False, export: Path | None = None):
    """Return a fresh MuJoCo model for the kitchen scene."""
    import mujoco

    xml = scene_xml(include_visual_fly=include_visual_fly)
    if export is not None:
        Path(export).parent.mkdir(parents=True, exist_ok=True)
        Path(export).write_text(xml, encoding="utf-8")
    return mujoco.MjModel.from_xml_string(xml)


def gaps_at(point) -> list[float]:
    """Signed surface gaps to all five fixed banana proxies."""
    return [float(signed_surface_gap(point, surface)) for surface in banana_surfaces()]


def signed_gap(point, index: int) -> float:
    return float(signed_surface_gap(point, banana_surfaces()[int(index)]))
