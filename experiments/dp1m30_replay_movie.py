"""Render six short neural-only visualizations from the archived 30-degree replays.

Each frame advances one recorded 10-ms bin. No trajectory or flight is run.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "reports" / "dp1m30" / "screen"
REPLAY = SCREEN / "replay"
OUT = SCREEN
SEEDS = (311, 313)
CONDITIONS = ("left", "right", "blank")
W, H, FPS = 1280, 720, 10
BG, PANEL, INK = "#f7f8f7", "#ffffff", "#252b2a"
LEFT, RIGHT, GRID, MUTED = "#2d7fb8", "#cb7734", "#d9dedb", "#6a706d"


def font(size: int, bold: bool = False):
    candidates = (["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/malgunbd.ttf"] if bold else
                  ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/malgun.ttf"])
    candidates += ["C:/Windows/Fonts/arial.ttf"]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def load_selection():
    p = SCREEN / "frozen-selection.json"
    if not p.exists():
        raise FileNotFoundError(f"waiting for functional selection manifest: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def prepare(replay: dict, selection: dict):
    dp = replay["dp1m_adPN_per_cell_spikes"]
    chosen = list(selection.get("selected_types", []))
    label = "qualified selected pair" if selection.get("status") == "frozen" and chosen else "descriptive nonqualifier"
    if not chosen:
        # If the screen has no passing candidate, display the already documented
        # historical bilateral DP1m relay type only as a labeled comparator.
        prior = json.loads((ROOT / "reports" / "dp1m-trace.json").read_text(encoding="utf-8"))
        typ = prior.get("selected_type")
        if typ and typ in replay["dn_type_means_spikes_per_bin_lr"]:
            chosen = [typ]
        else:
            raise ValueError("no qualifying candidate and no available descriptive bilateral type")
    missing = [t for t in chosen if t not in replay["dn_type_means_spikes_per_bin_lr"]]
    if missing:
        raise ValueError(f"selected type(s) absent from replay: {missing}")
    values = replay["dn_type_means_spikes_per_bin_lr"]
    n = len(chosen)
    dn_l = [sum(values[t][i][0] for t in chosen) / n for i in range(len(replay["time_s"]))]
    dn_r = [sum(values[t][i][1] for t in chosen) / n for i in range(len(replay["time_s"]))]
    return {
        "seed": replay["seed"], "condition": replay["condition"],
        "types": chosen, "type_label": label,
        "dp_left": list(map(float, dp["left"])), "dp_right": list(map(float, dp["right"])),
        "dn_left": dn_l, "dn_right": dn_r,
        "time_s": list(map(float, replay["time_s"])),
        "rates": replay["rates_applied_hz_lr"],
    }


def frame(data: dict, idx: int) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    title, body, small = font(26, True), font(17), font(14)
    d.text((36, 24), f"Neural replay · seed {data['seed']} · odor {data['condition']}", fill=INK, font=title)
    d.text((36, 61), "Archived odor-rate inputs replayed through v783 · no flight rerun", fill=MUTED, font=small)
    st = ", ".join(data["types"])
    d.text((W - 36, 31), f"DN: {st} · {data['type_label']}", fill=MUTED, font=small, anchor="ra")
    t = data["time_s"][idx]
    rates = data["rates"][idx]
    d.text((W - 36, 54), f"t = {t:.2f} s · ORN drive L/R = {rates[0]:.1f}/{rates[1]:.1f} Hz", fill=MUTED, font=small, anchor="ra")

    plots = [
        ("DP1m_adPN · left cell", data["dp_left"], LEFT),
        ("DP1m_adPN · right cell", data["dp_right"], RIGHT),
        (f"{st} · left type mean", data["dn_left"], LEFT),
        (f"{st} · right type mean", data["dn_right"], RIGHT),
    ]
    x0, x1, top, plot_h, gap = 280, W - 70, 115, 118, 24
    for row, (name, vals, color) in enumerate(plots):
        y0 = top + row * (plot_h + gap)
        d.rounded_rectangle((30, y0, W - 30, y0 + plot_h), radius=10, fill=PANEL, outline=GRID, width=1)
        d.text((48, y0 + 18), name, fill=INK, font=body)
        d.text((48, y0 + 47), f"bin {idx + 1:02d} · {vals[idx]:.2f}", fill=color, font=small)
        gx0, gx1 = x0, x1
        gy0, gy1 = y0 + 18, y0 + plot_h - 26
        d.line((gx0, gy1, gx1, gy1), fill=GRID, width=1)
        for tick in range(4):
            xx = gx0 + (gx1 - gx0) * tick / 3
            d.line((xx, gy0, xx, gy1), fill=GRID, width=1)
            d.text((xx, gy1 + 4), f"{tick * 0.1:.1f}s", fill=MUTED, font=small, anchor="ma")
        history = vals[:idx + 1]
        max_v = max(1.0, max(vals))
        bw = (gx1 - gx0) / len(vals)
        for k, v in enumerate(history):
            if v <= 0:
                continue
            bh = max(2, (gy1 - gy0 - 3) * v / max_v)
            d.rectangle((gx0 + k * bw + 1, gy1 - bh, gx0 + (k + .72) * bw, gy1 - 1), fill=color)
    d.text((W / 2, H - 20), "Bars show spikes per 10 ms bin; type means average cells in that bilateral type.", fill=MUTED, font=small, anchor="ms")
    return im


def render_one(seed: int, condition: str, selection: dict):
    src = REPLAY / f"s{seed}-{condition}.json"
    if not src.is_file():
        raise FileNotFoundError(f"replay not ready: {src}")
    replay = json.loads(src.read_text(encoding="utf-8"))
    if replay.get("seed") != seed or replay.get("condition") != condition:
        raise ValueError(f"replay identity mismatch in {src}")
    if replay.get("baseline_consistency") is not True or replay.get("deviations"):
        raise ValueError(f"baseline replay failed checks: {src}")
    data = prepare(replay, selection)
    out = OUT / f"anatomy-replay-s{seed}-{condition}.mp4"
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg unavailable")
    # Use NVENC when installed; software x264 is the reproducible fallback.
    encoders = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
    raw_frames = [frame(data, i).tobytes() for i in range(len(data["time_s"]))]
    attempts = []
    codecs = ([ ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "22"]),
                ("libx264", ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]) ]
              if "h264_nvenc" in encoders else [("libx264", ["-c:v", "libx264", "-preset", "medium", "-crf", "20"])])
    encoder_used = None
    for codec_name, codec_args in codecs:
        cmd = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", *codec_args, "-pix_fmt", "yuv420p", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            for raw in raw_frames:
                proc.stdin.write(raw)
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill(); proc.wait()
        attempts.append({"encoder": codec_name, "exit_code": rc, "stderr": stderr.strip()})
        if rc == 0:
            encoder_used = codec_name
            break
    if encoder_used is None:
        raise RuntimeError(f"video encode failed for {out}: {attempts}")
    # Fully decode output; successful probe alone does not prove all frames decode.
    dec = subprocess.run([ffmpeg, "-v", "error", "-i", str(out), "-f", "null", "-"], capture_output=True, text=True)
    if dec.returncode:
        raise RuntimeError(f"full video decode failed for {out}: {dec.stderr}")
    meta = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                           "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(out)],
                          capture_output=True, text=True, check=True)
    stream = json.loads(meta.stdout)["streams"][0]
    if (int(stream["width"]) != W or int(stream["height"]) != H or
            stream["avg_frame_rate"] != f"{FPS}/1" or int(stream["nb_read_frames"]) != len(data["time_s"])):
        raise RuntimeError(f"output geometry/frame mismatch: {out.name}: {stream}")
    line = {"file": out.name, "encoder": encoder_used, "bins": len(data["time_s"]),
            "width": W, "height": H, "fps": FPS, "decoded_all_frames": True,
            "types": data["types"], "type_label": data["type_label"], "encode_attempts": attempts}
    with (OUT / "render.log").open("a", encoding="utf-8") as log:
        log.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"{out.name}: {len(data['time_s'])} bins, {encoder_used}, selected {data['types']} ({data['type_label']})")


def main():
    selection = load_selection()
    for seed in SEEDS:
        for condition in CONDITIONS:
            render_one(seed, condition, selection)


if __name__ == "__main__":
    main()
