import bisect, json, subprocess
from math import cos, pi, sin

import mujoco
import numpy as np

import banana_guard as g

FPS, W, H, SPEED = 25, 480, 360, 0.5
FONT = r"C\:/Windows/Fonts/arial.ttf"
CONDITIONS = ("off", "on")

model = g.load_model()
data = mujoco.MjData(model)
payload = json.loads((g.ROOT / "reports" / "banana-brain-runs.json").read_text())
traces = payload["traces"]
trials = {t["condition"]: t for t in payload["trials"]
          if abs(t["offset_m"]) < 1e-10 and not t["ablated"] and t["condition"] in CONDITIONS}
times = {c: np.array([f["t"] for f in traces[c]], float) for c in CONDITIONS}
path = {c: [np.asarray(f["p"], float) for f in traces[c]] for c in CONDITIONS}
label = {"off": "Guard OFF", "on": "Guard ON"}


def marker(scn, p, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0.0, 0.0]), np.asarray(p, float),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def drawtext(text, x, y, size, colour, since=None):
    safe = "".join(ch for ch in text if ch.isalnum() or ch in " .-_|@()/")
    out = f"drawtext=fontfile='{FONT}':text='{safe}':x={x}:y={y}:fontsize={size}:fontcolor={colour}"
    return out + (f":enable='gte(t,{since / SPEED:.3f})'" if since is not None else "")


vf = ["drawbox=x=0:y=0:w=iw:h=46:color=black@0.85:t=fill",
      "drawbox=x=0:y=ih-42:w=iw:h=42:color=black@0.85:t=fill",
      drawtext(label["off"], 24, 13, 24, "white"),
      drawtext(label["on"], W + 24, 13, 24, "white"),
      drawtext("0.5x replay | cyan = fly and path | MuJoCo", 24, "h-32", 18, "white")]
for c in CONDITIONS:
    vf.append(drawtext(f"{c.upper()} {trials[c]['outcome']} @ {trials[c]['first_event_s']:.2f}s",
                       (0 if c == "off" else W) + 24, 54, 20, "cyan", trials[c]["first_event_s"]))
out = g.ROOT / "reports" / "banana-brain-defense.mp4"
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                         "-pix_fmt", "rgb24", "-s", f"{2 * W}x{H}", "-r", str(FPS), "-i", "-",
                         "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                         "-vf", ",".join(vf), str(out)], stdin=subprocess.PIPE)

renderer = mujoco.Renderer(model, H, W)
cam = mujoco.MjvCamera()
mujoco.mjv_defaultFreeCamera(model, cam)
cam.lookat[:] = [0.19, -0.06, 0.40]
cam.azimuth, cam.elevation, cam.distance = 63.0, -38.0, 0.93

end = max(times[c][-1] for c in CONDITIONS)
for n in range(int(round((end / SPEED + 1.0) * FPS))):
    tsim = n / FPS * SPEED
    sides = []
    for c in CONDITIONS:
        i = min(max(bisect.bisect_right(times[c], tsim) - 1, 0), len(traces[c]) - 1)
        frame = traces[c][i]
        data.qpos[:] = frame["q"]
        data.mocap_pos[0] = frame["p"]
        yaw = float(frame["yaw"])
        data.mocap_quat[0] = [cos((yaw - pi) / 2), 0.0, 0.0, sin((yaw - pi) / 2)]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        for p in path[c][max(0, i - 10):i]:
            marker(renderer.scene, p, 0.0035, [0, 1, 1, 0.55])
        marker(renderer.scene, frame["p"], 0.007, [0, 1, 1, 1])
        sides.append(renderer.render())
    proc.stdin.write(np.hstack(sides).astype(np.uint8).tobytes())
proc.stdin.close()
proc.wait()
renderer.close()
