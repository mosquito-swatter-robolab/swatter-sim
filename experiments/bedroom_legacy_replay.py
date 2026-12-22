"""Render the frozen two-arm benchmark with the D07 replay presentation."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import bedroom_scene_replay as display

SEEDS = (410002, 410080)
ARMS = ("left", "right")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def restore(model, state, pose, point):
    state.qpos[:] = pose
    state.mocap_pos[model.body("mosquito").mocapid[0]] = point
    mj.mj_forward(model, state)


def title(img, seed, label, view, status, note):
    w, h = img.size
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=17)
    draw.rectangle((0, 0, w, 51), fill="#101928")
    draw.text((12, 4), f"SEED {seed}  |  {label}", font=font, fill="white")
    draw.text((12, 27), view, font=font, fill="#bdd4ff")
    draw.rectangle((0, h - 48, w, h), fill="#101928")
    draw.text((12, h - 44), status, font=font, fill="white")
    draw.text((12, h - 22), note, font=font, fill="#ffb2a5")


def status_at(run, tick):
    at = min(tick, run["ticks"])
    event = "REPLAY" if tick < run["ticks"] else run["outcome"].replace("_", " ").upper()
    return f"TICK {at:03d}  |  {at * .01:.2f} s  |  {event}"


def fixed_panel(renderer, model, state, run, tick, view, colors, pose):
    image = display.panel(renderer, model, state, run, tick, view, colors, pose, None)
    label = "TWO-ARM ROBOT" if run["scenario"] == "robot" else "MEDIUM LIGHT TRAP"
    title(image, run["seed"], label, display.VIEWS[view][4], status_at(run, tick),
          "Red: robot exclusion zone  |  Cyan: target marker enlarged")
    return image


def detail_panel(renderer, model, state, run, tick, colors, pose, focus, camera):
    trace = run["trace"]
    row = trace[min(tick, run["ticks"]) - 1] if tick else None
    point = row["mocap_pos_xyz_m"] if row else run["start_xyz_m"]
    restore(model, state, row["qpos_rad"] if row else pose, point)
    model.geom_rgba[:] = colors
    for obj in ("uv_trap_housing", "uv_trap_funnel"):
        model.geom_rgba[model.geom(obj).id, 3] = 0
    model.vis.global_.orthographic = False
    renderer.update_scene(state, camera)
    scene = renderer.scene
    path = [frame["target_xyz_m"] for frame in trace[max(0, tick - 45):tick:2]]
    for start, end in zip(path, path[1:]):
        display.bar(scene, start, end, .002, display.FLIGHT)
    display.ball(scene, point, .007, display.FLIGHT)
    if focus["kind"] == "contact" and tick >= focus["tick_index"] + 1:
        display.ball(scene, focus["world_point"], .010, [1, .84, .2, 1])
    if focus["kind"] == "miss" and tick >= focus["tick_index"] + 1:
        witness = trace[focus["tick_index"]]["target_xyz_m"]
        display.ball(scene, witness, .007, [1, .84, .2, 1])
    image = Image.fromarray(renderer.render()).point(display.DISPLAY_TONES)
    arm = ARMS[focus["face_index"]]
    note = (f"{arm}: contact at {focus['event_time_s']:.4f} s" if focus["kind"] == "contact"
            else f"{arm}: closest sampled gap {1000 * focus['clearance_m']:.1f} mm at {focus['sampled_time_s']:.2f} s")
    title(image, run["seed"], "TWO-ARM ROBOT", "CONTACT DETAIL" if focus["kind"] == "contact" else "CLOSEST PASS",
          status_at(run, tick), note)
    return image


def record(args, seed, frozen, legacy):
    source = args.simulator / "reports" / "bedroom-racket"
    record = json.loads((source / f"bedroom-replay-selection-{seed}.json").read_text(encoding="utf-8"))
    runs = [frozen.run_episode(seed, name, include_trace=True) for name in ("robot", "trap_medium")]
    for run in runs:
        expected = record["frozen_benchmark_pair"][run["scenario"]]
        for field in ("outcome", "ticks", "entered", "arm_capture", "arm_intrusion", "racket_contact_arm",
                      "racket_contact_world_xyz_m", "racket_contact_fraction"):
            if field == "racket_contact_world_xyz_m" and expected[field] is not None:
                np.testing.assert_allclose(run[field], expected[field], atol=1e-9, rtol=0)
            elif field == "racket_contact_fraction" and expected[field] is not None:
                np.testing.assert_allclose(run[field], expected[field], atol=1e-9, rtol=0)
            elif run[field] != expected[field]:
                raise ValueError(f"{seed}/{run['scenario']} {field}: {run[field]} does not match {expected[field]}")

    robot = runs[0]
    focus = legacy._contact_focus(robot["trace"], robot["scene"])
    sample = robot["trace"][focus["tick_index"]]
    focus["sampled_time_s"] = sample["time_s"]
    if focus["kind"] == "contact":
        focus["event_time_s"] = (focus["tick_index"] + focus["fraction"]) * .01
    model, state = frozen.build_bedroom_scene()
    colors = model.geom_rgba.copy()
    initial = state.qpos.copy()
    restore(model, state, sample["qpos_rad"], sample["mocap_pos_xyz_m"])
    arm = ARMS[focus["face_index"]]
    wrist = state.body(f"{arm}_wrist_3_link").xpos.copy()
    frame = {
        "racket_contact_face_center_xyz_m": sample["racket_face_centers_xyz_m"][focus["face_index"]],
        "racket_contact_face_normal_xyz": sample["racket_face_normals_xyz"][focus["face_index"]],
    }
    camera = display.camera_for("contact", {"trace": [frame]}, model, wrist)
    if focus["kind"] == "miss":
        # Keep the target and disk in the same shot at the recorded nearest pass.
        camera.lookat[:] = (camera.lookat + np.asarray(sample["target_xyz_m"])) * .5
        camera.distance = max(camera.distance, 3.4 * np.linalg.norm(np.asarray(sample["target_xyz_m"]) - camera.lookat))
    terminal = max(run["ticks"] for run in runs)
    grid = list(range(0, terminal + 4, 4))
    grid += [grid[-1]] * display.FPS
    print(f"{seed} {[(r['outcome'], r['ticks']) for r in runs]} {focus}", flush=True)
    with mj.Renderer(model, height=display.HEIGHT, width=display.WIDTH) as renderer:
        for view in (args.view,) if args.view else (*display.VIEWS, "detail"):
            pair = view != "detail"
            width = display.WIDTH * (2 if pair else 1)
            path = args.output / f"bedroom-two-arm-{seed}-{view}.mp4"
            command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                       "-pix_fmt", "rgb24", "-s", f"{width}x{display.HEIGHT}", "-r", str(display.FPS),
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for tick in grid:
                    if pair:
                        img = Image.new("RGB", (width, display.HEIGHT))
                        for column, run in enumerate(runs):
                            panel = fixed_panel(renderer, model, state, run, tick, view, colors, initial)
                            img.paste(panel, (column * display.WIDTH, 0))
                    else:
                        img = detail_panel(renderer, model, state, robot, tick, colors, initial, focus, camera)
                    encoder.stdin.write(img.tobytes())
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError(f"Encoding {path.name} failed")
    (args.output / f"bedroom-two-arm-{seed}.json").write_text(json.dumps({
        "seed": seed, "arms": 2, "simulator_source": "reports/bedroom-racket/bedroom-racket-frozen.py",
        "verified_record": f"bedroom-replay-selection-{seed}.json",
        "fps": display.FPS, "presentation_frame_to_tick": grid,
        "focus": focus, "outcomes": [{"condition": r["scenario"], "outcome": r["outcome"], "tick": r["ticks"]} for r in runs],
    }, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--view", choices=(*display.VIEWS, "detail"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = load_module("frozen", args.simulator / "reports/bedroom-racket/bedroom-racket-frozen.py")
    frozen.UR10E_XML = display.bedroom.UR10E_XML
    legacy = load_module("legacy", args.simulator / "reports/bedroom_replay.py")
    for seed in (args.seed,) if args.seed else SEEDS:
        record(args, seed, frozen, legacy)
