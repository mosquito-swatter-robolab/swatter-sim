import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swatter.sim import bedroom_demo as b

ASSET = ROOT / "src" / "swatter" / "assets" / "mycobot_280_m5.xml"
FRUIT = np.array([0.015, -0.06462, 0.52114])
START_X, SPEED, DEADLINE = 0.47, 0.14, 4.0
FLY_R, SWATTER_R, SWATTER_T, GUARD_R = 0.0015, 0.064, 0.0020, 0.6
OFFSETS = (-0.025, -0.0125, 0.0, 0.0125, 0.025)
SEED = 7


def _fly_pos(t, off):
    return np.array([max(FRUIT[0], START_X - SPEED * t), FRUIT[1] + off, FRUIT[2]])


def _banana_pts():
    return [(FRUIT[0] + 0.010 * t * t, FRUIT[1] + 0.058 * t, FRUIT[2] + 0.004 * t * t)
            for t in np.linspace(-1.0, 1.0, 6)]


def _decorate(root):
    wb = root.find("worldbody")
    pts = _banana_pts()
    for i in range(len(pts) - 1):
        ET.SubElement(wb, "geom", name=f"banana_{i}", type="capsule",
                      fromto=" ".join(f"{v:.6f}" for v in pts[i] + pts[i + 1]),
                      size="0.0085", rgba="0.97 0.84 0.10 1", group="0",
                      contype="0", conaffinity="0")
    body = ET.SubElement(wb, "body", name="mosquito", mocap="true",
                         pos=f"{START_X} {FRUIT[1]} {FRUIT[2]}")

    def geom(name, type_, size, pos="0 0 0", rgba="1 1 1 1"):
        ET.SubElement(body, "geom", name=name, type=type_, size=size, pos=pos,
                      rgba=rgba, group="0", contype="0", conaffinity="0")

    geom("fly_body", "sphere", f"{FLY_R}", rgba="0.75 0.45 0.10 1")
    geom("fly_thorax", "sphere", "0.0009", "-0.0018 0 0", "0.70 0.40 0.08 1")
    for s in (-1, 1):
        geom(f"fly_eye_{s}", "sphere", "0.0006", f"-0.0022 {0.0006 * s} 0.0004", "0.85 0.05 0.05 1")
        geom(f"fly_wing_{s}", "box", "0.0016 0.0014 0.0001",
             f"0 {0.0018 * s} 0.0010", "0.85 0.90 1.0 0.35")
    for i, xyz in enumerate(b.CAMERA_POSITIONS_XYZ_M[:2]):
        q = b._look_at(np.asarray(xyz, float), (0.0, 0.1, 0.95))
        ET.SubElement(wb, "camera", name=f"nir_camera_{i}",
                      pos=" ".join(f"{v:.6f}" for v in xyz),
                      quat=" ".join(f"{v:.6f}" for v in q), fovy=f"{b.CAMERA_FOVY_DEG}")
    ET.SubElement(wb, "geom", name="tabletop", type="box", group="0",
                  pos=f"{(START_X + FRUIT[0]) / 2:.4f} {FRUIT[1]:.5f} 0.085",
                  size="0.30 0.20 0.01", rgba="0.5 0.45 0.4 1", contype="0", conaffinity="0")


def load_model(export=None):
    root = ET.parse(ASSET).getroot()
    root.set("model", "banana_guard")
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("gravity", "0 0 0")
    opt.set("timestep", "0.002")
    _decorate(root)
    xml = ET.tostring(root, encoding="unicode")
    if export:
        Path(export).write_text(xml, encoding="utf-8")
    return mujoco.MjModel.from_xml_string(xml)


def run_trial(model, cond, off, seed, *, pilot=None, observer=None):
    flight_position = pilot if pilot is not None else _fly_pos
    data = mujoco.MjData(model)
    obj = mujoco.mjtObj.mjOBJ_GEOM
    j0 = next(j for j in range(model.njnt) if model.jnt_qposadr[j] == 0)
    a0 = next(a for a in range(model.nu) if model.actuator_trnid[a, 0] == j0)
    mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mosquito")]
    site = model.site("demo_swatter_site").id
    fly = mujoco.mj_name2id(model, obj, "fly_body")
    banana = [mujoco.mj_name2id(model, obj, f"banana_{i}") for i in range(5)]
    data.qpos[j0] = 1.5
    data.ctrl[:] = 0.0
    data.ctrl[a0] = 1.5
    mujoco.mj_forward(model, data)
    srng = b.stream_rng(seed, "bedroom.sensor")
    drng = b.stream_rng(seed, "bedroom.physical_sensor_drop")
    queue, drops, frames, delivered, misses = [], 0, 0, 0, 0
    cmd_t = deliv_t = event_t = None
    outcome = "no_event"
    dt = model.opt.timestep
    sub = max(1, round(b.TICK_S / dt))
    ticks = round(DEADLINE / (sub * dt))
    for tick in range(ticks):
        if tick % int(b.CAMERA_CADENCE_TICKS) == 0:
            pos = flight_position(data.time, off)
            data.mocap_pos[mocap] = pos
            mujoco.mj_forward(model, data)
            est = b._stereo_estimate(pos, srng, model, data)
            frames += 1
            if est is None:
                misses += 1
            elif drng.random() < b.PHYSICAL_DEFAULT_SENSOR_DROP_PROBABILITY:
                drops += 1
            else:
                queue.append((tick + int(np.ceil(b.PHYSICAL_DEFAULT_SENSOR_DELAY_S / b.TICK_S)), est))
        while queue and queue[0][0] <= tick:
            _, est = queue.pop(0)
            delivered += 1
            deliv_t = data.time if deliv_t is None else deliv_t
            if np.linalg.norm(est - FRUIT) <= GUARD_R and cond == "on" and cmd_t is None:
                data.ctrl[a0] = 0.0
                cmd_t = data.time
        for _ in range(sub):
            mujoco.mj_step(model, data)
            data.mocap_pos[mocap] = flight_position(data.time, off)
            mujoco.mj_forward(model, data)
            p = data.mocap_pos[mocap]
            near = min(mujoco.mj_geomDistance(model, data, fly, g, 0.05, np.zeros(6)) for g in banana)
            rot = data.site_xmat[site].reshape(3, 3)
            loc = rot.T @ (p - data.site_xpos[site])
            plane = np.hypot(loc[0], loc[1]) <= SWATTER_R and abs(loc[2]) <= FLY_R + SWATTER_T
            if near <= 0.0 or plane:
                outcome = "banana_arrival" if near <= 0.0 else "swatter_contact"
                event_t = data.time
                if observer is not None:
                    observer(data, outcome)
                break
        if outcome == "no_event":
            if observer is not None:
                observer(data, None)
        if outcome != "no_event":
            break
    return {"condition": cond, "offset_m": off, "seed": seed, "outcome": outcome,
            "first_event_s": event_t, "first_command_s": cmd_t,
            "first_delivery_s": deliv_t, "q0_displacement_rad": float(data.qpos[j0] - 1.5),
            "delivered": delivered, "misses": misses, "drops": drops, "frames": frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml")
    args = ap.parse_args()
    model = load_model(args.xml)
    trials = [run_trial(model, c, o, SEED) for o in OFFSETS for c in ("off", "on")]
    paired = {}
    for off in OFFSETS:
        o = next(t for t in trials if t["offset_m"] == off and t["condition"] == "off")
        n = next(t for t in trials if t["offset_m"] == off and t["condition"] == "on")
        paired[f"{off:+.4f}"] = {"off": o["outcome"], "on": n["outcome"],
                                 "off_event_s": o["first_event_s"], "on_event_s": n["first_event_s"],
                                 "on_command_s": n["first_command_s"],
                                 "guard_changed_outcome": o["outcome"] != n["outcome"]}
    print(json.dumps({"trials": trials, "paired": paired,
                      "sensor": {"ambient_lux": b.AMBIENT_LUX,
                                 "nir_led_wavelength_nm": b.NIR_LED_WAVELENGTH_NM,
                                 "detection": "geometry: mj_geomDistance vs banana capsules; "
                                              "swatter site-plane radial/thickness test"},
                      "config": {"gravity": "0 0 0", "substeps": 5, "deadline_s": DEADLINE,
                                 "speed_m_s": SPEED, "fly_radius_m": FLY_R}}, indent=2))


if __name__ == "__main__":
    main()
