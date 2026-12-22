"""Render the archived four-arm comparison without altering its physics."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from swatter.sim import bedroom_demo as bedroom


WIDTH, HEIGHT, FPS = 640, 480, 25
SEED = 410042
VIEWS = {
    "overview": (-135, -40, 7.5, False, "BIRD'S EYE"),
    "top": (90, -90, 7.8, True, "TOP  |  HEAD UP  |  +X RIGHT"),
    "side": (180, 0, 7.5, True, "RIGHT SIDE  |  +Z UP  |  FOOT RIGHT"),
}
ZONE = [1.0, 0.23, 0.19, 0.89]
FLIGHT = [0.16, 0.88, 0.94, 1.0]
IDENTITY = np.eye(3).ravel()
DISPLAY_TONES = [round(255 * (i / 255) ** .74) for i in range(256)] * 3


def marker(scene, kind, pos, size, color):
    if scene.ngeom == scene.maxgeom:
        raise RuntimeError("Replay ran out of display geoms")
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, kind, np.array(size), np.array(pos), IDENTITY, np.array(color, np.float32))
    scene.ngeom += 1
    return geom


def ball(scene, pos, radius, color):
    marker(scene, mj.mjtGeom.mjGEOM_SPHERE, pos, [radius] * 3, color)


def bar(scene, start, end, width, color):
    geom = marker(scene, mj.mjtGeom.mjGEOM_CAPSULE, start, [width] * 3, color)
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, width, np.array(start), np.array(end))
    if color is ZONE:
        geom.emission = .4


def human(scene, center):
    skin = [0.83, 0.60, 0.45, 1.0]
    shirt = [0.32, 0.63, 0.74, 1.0]
    pants = [0.27, 0.33, 0.43, 1.0]
    marker(scene, mj.mjtGeom.mjGEOM_ELLIPSOID, center + [0, -0.08, 0], [0.20, 0.28, 0.13], shirt)
    marker(scene, mj.mjtGeom.mjGEOM_ELLIPSOID, center + [0, -0.47, 0.02], [0.095, 0.125, 0.105], skin)
    marker(scene, mj.mjtGeom.mjGEOM_ELLIPSOID, center + [0, -0.515, 0.075], [0.096, 0.085, 0.053], pants)
    for sign in (-1, 1):
        offset = sign * 0.22
        bar(scene, center + [offset, -0.21, 0.015], center + [offset, 0.02, -.025], 0.047, shirt)
        bar(scene, center + [offset, 0.02, -.025], center + [offset, 0.21, -.025], 0.039, skin)
        bar(scene, center + [sign * .095, 0.14, -.03], center + [sign * .095, 0.55, -.06], .075, pants)
        bar(scene, center + [sign * .095, 0.55, -.06], center + [sign * .095, 0.60, -.018], .048, skin)


def zone_outline(scene, center, half_size):
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            edge = half_size.copy()
            edge[other] *= (a, b)
            start, end = center + edge, center + edge
            start[axis] = center[axis] - half_size[axis]
            bar(scene, start, end, 0.012, ZONE)


def camera_for(view, run, model, contact_wrist):
    camera = mj.MjvCamera()
    if view != "contact":
        camera.azimuth, camera.elevation, camera.distance, orthographic, _ = VIEWS[view]
        camera.lookat[:] = (0, 0, 0.87)
        model.vis.global_.orthographic = orthographic
        return camera
    hit = run["trace"][-1]
    center = np.array(hit["racket_contact_face_center_xyz_m"])
    normal = np.array(hit["racket_contact_face_normal_xyz"])
    if normal[2] < 0:
        normal *= -1
    # Offset the viewing direction to keep the disk surface and edge visible.
    tangent = center - contact_wrist
    tangent -= np.dot(tangent, normal) * normal
    if np.linalg.norm(tangent) < 1e-5:
        tangent = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    tangent /= np.linalg.norm(tangent)
    direction = normal * np.cos(np.deg2rad(20)) + tangent * np.sin(np.deg2rad(20))
    camera.lookat[:] = center
    camera.azimuth = np.degrees(np.arctan2(direction[1], direction[0])) - 180
    camera.elevation = -np.degrees(np.arcsin(direction[2]))
    camera.distance = 0.53
    model.vis.global_.orthographic = False
    return camera


def panel(renderer, model, data, run, tick, view, colors, initial_pose, contact_wrist):
    row = run["trace"][min(tick, run["ticks"]) - 1] if tick else {
        "qpos_rad": initial_pose, "mocap_pos_xyz_m": run["start_xyz_m"],
    }
    data.qpos[:] = row["qpos_rad"]
    data.mocap_pos[model.body("mosquito").mocapid[0]] = row["mocap_pos_xyz_m"]
    mj.mj_forward(model, data)
    camera = camera_for(view, run, model, contact_wrist)
    robot = run["scenario"] == "robot"
    model.geom_rgba[:] = colors
    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name
        body = model.body(model.geom_bodyid[geom_id]).name
        if name in ("human_surrogate", "protected_zone") or (
            name.startswith("uv_trap_") if robot else
            (name.startswith(bedroom.ARM_PREFIXES_4) or body.startswith(bedroom.ARM_PREFIXES_4))
        ):
            model.geom_rgba[geom_id, 3] = 0
    renderer.update_scene(data, camera)
    scene = renderer.scene
    zone = model.geom("protected_zone")
    if view != "contact":
        human(scene, data.geom_xpos[model.geom("human_surrogate").id])
        zone_outline(scene, data.geom_xpos[zone.id], zone.size)
        for index in range(2):
            ball(scene, data.cam_xpos[model.camera(f"nir_camera_{index}").id], .065, [1, .82, .3, 1])
    path = [f["target_xyz_m"] for f in run["trace"][max(0, tick - 100):tick:3]]
    for start, end in zip(path, path[1:]):
        bar(scene, start, end, .009 if view != "contact" else .002, FLIGHT)
    ball(scene, row["mocap_pos_xyz_m"], .032 if view != "contact" else .007, FLIGHT)
    if view == "contact" and tick >= run["ticks"]:
        ball(scene, row["racket_contact_world_xyz_m"], .010, [1, .84, .2, 1])
    img = Image.fromarray(renderer.render()).point(DISPLAY_TONES)
    if view == "top":
        # Match the convention of the D07 plan with +X right and +Y down.
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=17)
    draw.rectangle((0, 0, WIDTH, 51), fill="#101928")
    label = "FOUR-ARM ROBOT" if robot else "MEDIUM LIGHT TRAP"
    draw.text((12, 4), f"SEED {SEED}  |  {label}", font=font, fill="white")
    name = "CONTACT DETAIL" if view == "contact" else VIEWS[view][4]
    draw.text((12, 27), name, font=font, fill="#bdd4ff")
    draw.rectangle((0, HEIGHT - 48, WIDTH, HEIGHT), fill="#101928")
    reached = tick >= run["ticks"]
    event = ("CAPTURE" if robot else "PROTECTED ENTRY") if reached else "REPLAY"
    at_tick = min(tick, run["ticks"])
    draw.text((12, HEIGHT - 44), f"TICK {at_tick:03d}  |  {at_tick * .01:.2f} s  |  {event}", font=font, fill="white")
    note = "Red: robot exclusion zone  |  Cyan: target marker enlarged"
    if view == "side" and robot:
        clearance = row.get("protected_clearance_m")
        value = f"{clearance * 1000:.1f} mm" if clearance is not None and row.get("protected_clearance_sampled") else "not sampled"
        note = f"Sampled clearance: {value}  |  prediction threshold: 50 mm"
    if view == "contact":
        note = f"Arm: {run['trace'][-1]['racket_contact_arm']}  |  Yellow: recorded contact point"
    draw.text((12, HEIGHT - 22), note, font=font, fill="#ffb2a5")
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = dict(arm_count=4, pillow_layout="clearance", include_trace=True)
    runs = [bedroom.run_episode(SEED, "robot", physical_policy="feasible_arrival", **settings),
            bedroom.run_episode(SEED, "trap_medium", **settings)]
    assert [(r["outcome"], r["ticks"]) for r in runs] == [("arm_capture", 293), ("protected_entry", 350)]
    assert all(runs[0][key] == 0 for key in ("arm_intrusion_events", "inter_arm_contact_events", "arm_self_contact_events"))
    model, data = bedroom.build_bedroom_scene(arm_count=4, pillow_layout="clearance")
    colors = model.geom_rgba.copy()
    initial_pose = data.qpos.copy()
    hit = runs[0]["trace"][-1]
    data.qpos[:] = hit["qpos_rad"]
    mj.mj_forward(model, data)
    contact_wrist = data.body(f"{hit['racket_contact_arm']}_wrist_3_link").xpos.copy()
    frames = list(range(0, 353, 4)) + [352] * FPS
    with ExitStack() as stack:
        renderer = stack.enter_context(mj.Renderer(model, height=HEIGHT, width=WIDTH))
        for view in (*VIEWS, "contact"):
            print(f"Rendering {view}", flush=True)
            width = WIDTH if view == "contact" else 2 * WIDTH
            path = args.output / f"bedroom-410042-{view}.mp4"
            command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                       "-pix_fmt", "rgb24", "-s", f"{width}x{HEIGHT}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for tick in frames:
                    img = panel(renderer, model, data, runs[0], tick, view, colors, initial_pose, contact_wrist)
                    if view != "contact":
                        right = panel(renderer, model, data, runs[1], tick, view, colors, initial_pose, contact_wrist)
                        pair = Image.new("RGB", (width, HEIGHT))
                        pair.paste(img, (0, 0))
                        pair.paste(right, (WIDTH, 0))
                        img = pair
                    if (tick, view) == (0, "overview"):
                        img.crop((0, 0, WIDTH, HEIGHT)).save(args.output / "bedroom-410042-initial.png")
                    encoder.stdin.write(img.tobytes())
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError(f"Encoding {path.name} failed")
    (args.output / "bedroom-410042-replay.json").write_text(json.dumps({
        "seed": SEED, "fps": FPS, "presentation_frame_to_tick": frames,
        "outcomes": [{"scenario": r["scenario"], "outcome": r["outcome"], "tick": r["ticks"]} for r in runs],
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
