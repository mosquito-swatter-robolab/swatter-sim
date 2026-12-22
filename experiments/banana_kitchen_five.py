"""Measure unique approaches to five simultaneous synthetic banana sources."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


def run(root, output, duration, seed, blank):
    sys.path.insert(0, str(root / "experiments"))
    from antenna_steering import AntennaSteering
    import banana_connectome as trial
    import banana_guard as guard
    from banana_choice_gap import signed_surface_gap
    from flybody_wing import Fly
    from flywire783 import Brain

    # Relative bunch centers from the Three.js carousel, held stationary for
    # this odor test. Each bunch uses the prior trial's single-fruit proxy.
    angles = np.array([0.32, 1.58, 2.84, 4.10, 5.36])
    offsets = .523 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(5)))
    origin = guard.FRUIT.copy()
    sources = origin + offsets
    stems = np.array(guard._banana_pts())
    proxies = [stems + offset for offset in offsets]
    start = origin + [0.80, 0, 0]
    dt = .01
    threshold = .02
    brain = Brain(str(root), seed)
    fly = Fly(str(root), start, math.pi)
    steering = AntennaSteering()
    alpha = 1 - math.exp(-dt / trial.PN_TAU_S)
    pn_rate = 0.
    first = [None] * 5
    minima = [None] * 5
    frames = []
    output.parent.mkdir(parents=True, exist_ok=True)

    def record(t, xyz, yaw):
        gaps = [signed_surface_gap(xyz, proxy) for proxy in proxies]
        for index, gap in enumerate(gaps):
            gap = float(gap)
            minima[index] = gap if minima[index] is None else min(gap, minima[index])
            if first[index] is None and gap <= threshold:
                first[index] = round(t, 4)
        frames.append({"time_s": round(t, 4), "xyz_m": xyz.tolist(), "yaw_rad": yaw})

    def save(status):
        payload = {
            "seed": seed, "condition": "no_odor" if blank else "five_sources",
            "brain": "FlyWire 783", "body": "Flybody flight policy",
            "protocol": "Five stationary single-fruit proxies at carousel centers, synthetic bilateral odor rates summed and capped. No target ordering or heading input.",
            "planned_duration_s": duration, "sample_dt_s": dt, "interpolation_dt_s": .002, "surface_gap_threshold_m": threshold,
            "sources_xyz_m": sources.tolist(), "start_xyz_m": start.tolist(),
            "status": status, "first_approach_s": first, "minimum_gap_m": minima,
            "visited": sum(t is not None for t in first), "frames": frames,
        }
        pending = output.with_suffix(".tmp")
        pending.write_text(json.dumps(payload), encoding="utf-8")
        pending.replace(output)

    xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
    yaw = float(fly.yaw())
    record(0, xyz, yaw)
    save("running")
    status = "duration_reached"
    for tick in range(1, round(duration / dt) + 1):
        rates = np.zeros(2)
        if not blank:
            rates = np.minimum(trial.RATE_MAX_HZ, np.sum(
                [trial._firing_rates(xyz, yaw, source, "upwind") for source in sources], axis=0
            ))
        pn_left, pn_right = brain.step(*rates, ms=10, read_orn=True)
        pn_rate += alpha * ((pn_left + pn_right) / dt - pn_rate)
        gate = float(np.clip((pn_rate - 15.) / 100., 0., 1.))
        turn = steering.step([brain.orn_rates[0]], [brain.orn_rates[1]], gate, dt)
        fly.advance(trial.SPEED_M_S * gate, float(turn), dt)
        if fly.ended:
            status = "flight_terminated"
            break
        new_xyz = np.asarray(fly.pos(), dtype=float).reshape(3)
        new_yaw = float(fly.yaw())
        for sub in range(1, 6):
            fraction = sub / 5
            record((tick - 1 + fraction) * dt, xyz + fraction * (new_xyz - xyz), new_yaw)
        xyz, yaw = new_xyz, new_yaw
        if tick % 50 == 0:
            save("running")
            print(f"{tick * dt:.2f} s | {sum(t is not None for t in first)}/5", flush=True)
        if all(t is not None for t in first):
            status = "all_visited"
            break
    save(status)
    print(f"{status} | first approach: {first}", flush=True)


def render(trace_path, movie, ffmpeg):
    from PIL import Image, ImageDraw, ImageFont

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    if trace["status"] == "running":
        raise ValueError("The run is still in progress")
    frames = trace["frames"][::20]
    if frames[-1] != trace["frames"][-1]:
        frames.append(trace["frames"][-1])
    width, height = 820, 560
    xy = np.asarray([f["xyz_m"][:2] for f in frames])
    sources = np.asarray(trace["sources_xyz_m"])[:, :2]
    points = np.vstack((xy, sources))
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    scale = min(350 / max(np.ptp(points, axis=0).max(), .1), 320)
    title = ImageFont.load_default(size=24)
    font = ImageFont.load_default(size=17)
    first = trace["first_approach_s"]

    def pixel(point):
        x, y = (point - center) * scale
        return (260 + float(x), 285 - float(y))

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "25", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in [*range(len(frames)), *([len(frames) - 1] * 40)]:
            time = frames[index]["time_s"]
            frame = Image.new("RGB", (width, height), "#142126")
            draw = ImageDraw.Draw(frame)
            draw.text((24, 16), "FIVE BANANA SOURCES", font=title, fill="white")
            draw.text((24, 48), "Simulated XY trace | FlyWire 783 + Flybody | seed " + str(trace["seed"]), font=font, fill="#abd1c8")
            draw.rectangle((22, 80, 520, 501), fill="#1c2d31")
            pixels = [pixel(p) for p in xy[:index + 1]]
            if len(pixels) > 1:
                draw.line(pixels, fill="#65e6ef", width=3)
            x, y = pixels[-1]
            draw.ellipse((x-5, y-5, x+5, y+5), fill="#d8fbfc")
            for i, pos in enumerate(sources):
                reached = first[i] is not None and first[i] <= time
                x, y = pixel(pos)
                color = "#81e7a2" if reached else "#f0ca5c"
                draw.ellipse((x-9, y-9, x+9, y+9), outline=color, width=3)
                draw.text((x+12, y-9), str(i+1), font=font, fill=color)
                stamp = f"{first[i]:.3f} s" if reached else "—"
                draw.text((552, 185 + 41 * i), f"Source {i+1}   {stamp}", font=font, fill=color)
            visited = sum(t is not None and t <= time for t in first)
            draw.text((550, 103), f"{visited} of 5 approached", font=title, fill="white")
            draw.text((550, 138), f"{time:.2f} s simulated", font=font, fill="#abd1c8")
            draw.text((24, 526), "Approach requires a 3D surface gap of 20 mm or less. Rings mark source centers.", font=font, fill="white")
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--blank", action="store_true")
    parser.add_argument("--movie", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("duration must be positive")
    if args.movie:
        render(args.output, args.movie, args.ffmpeg)
    else:
        run(args.root, args.output, args.duration, args.seed, args.blank)
