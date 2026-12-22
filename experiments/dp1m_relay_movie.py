"""Append a synchronized neural relay strip to archived intact DP1m videos.

No MuJoCo or simulation is run. Source decoded frames retain their size and
orientation; the extra strip is drawn below each frame.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
TRIALS = ((31, "left"), (31, "right"), (43, "left"), (43, "right"))
STRIP_H = 284
BG = (250, 249, 245)
PANEL = (255, 255, 252)
INK = (37, 43, 44)
MUTED = (105, 109, 107)
GRID = (222, 223, 218)
PATH_COLORS = {"left": (45, 127, 184), "right": (203, 119, 52)}


def font(size):
    for path in ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if pathlib.Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


F11, F12, F14, F18 = (font(s) for s in (11, 12, 14, 18))


def expected_paths(seed, odor_side):
    stem = f"dp1m-intact-s{seed}-{odor_side}"
    return REPORTS / f"{stem}.mp4", REPORTS / f"dp1m-relay-{stem}.json"


def probe_video(path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
           "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(path)]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected exactly one video stream in {path}")
    return streams[0]


def verify_pair(seed, odor_side):
    video, relay_path = expected_paths(seed, odor_side)
    trial_json = REPORTS / f"dp1m-intact-s{seed}-{odor_side}.json"
    for p in (video, relay_path, trial_json):
        if not p.is_file():
            raise FileNotFoundError(p)
    relay = json.loads(relay_path.read_text(encoding="utf-8"))
    trial = json.loads(trial_json.read_text(encoding="utf-8"))
    if relay.get("status") != "verified":
        raise ValueError(f"Relay status is {relay.get('status')!r}: {relay_path.name}")
    if pathlib.Path(relay.get("source_trial", "")).name != trial_json.name:
        raise ValueError(f"Relay source_trial does not match {trial_json.name}")
    if relay.get("seed") != seed or relay.get("odor_side") != odor_side:
        raise ValueError(f"Relay identity mismatch in {relay_path.name}")
    checks = relay.get("framewise_checks", {})
    for key in ("rates", "counts", "dp", "orn"):
        check = checks.get(key, {})
        if check.get("exact") is not True or check.get("matching_frames") != 200 or check.get("total_frames") != 200:
            raise ValueError(f"Framewise {key} replay is not verified in {relay_path.name}: {check}")
    bins = relay.get("spike_counts_per_10ms_bin", [])
    cells = relay.get("path_cells", [])
    if relay.get("bin_ms") != 10 or len(bins) != 200 or len(cells) != 8:
        raise ValueError(f"Expected 200 10-ms bins and 8 named cells in {relay_path.name}")
    cell_ids = {str(c["root_id"]) for c in cells}
    if len(cell_ids) != 8:
        raise ValueError(f"Duplicate or missing path cell IDs in {relay_path.name}")
    for i, b in enumerate(bins):
        if set(map(str, b.get("cells", {}))) != cell_ids:
            raise ValueError(f"Cell ID mismatch in 10-ms bin {i} of {relay_path.name}")
    meta = probe_video(video)
    fps = meta.get("avg_frame_rate")
    if (int(meta.get("width", 0)) != 1440 or int(meta.get("height", 0)) != 900
            or fps != "25/1" or int(meta.get("nb_read_frames", 0)) != 201):
        raise ValueError(f"Unexpected source video timing/geometry in {video.name}: {meta}")
    if len(trial.get("frames", [])) != 201:
        raise ValueError(f"Original trial frame count mismatch in {trial_json.name}")
    return video, relay, bins, cells, meta


def draw_strip(width, relay, bins, cells, frame_index):
    """Draw 8 per-cell 10-ms bin bar histories, grouped by reported pathway."""
    strip = Image.new("RGB", (width, STRIP_H), BG)
    d = ImageDraw.Draw(strip)
    title = f"Neural relay · seed {relay['seed']} · odor {relay['odor_side']} · selected {relay.get('selected_type', 'unknown')}"
    d.text((18, 8), title, font=F18, fill=INK)
    d.text((width - 18, 13), "10 ms bins · archived neural replay on recorded flight frames · no flight rerun", font=F12, fill=MUTED, anchor="ra")
    d.text((18, 35), "Frame 0 shows the initial zero state; frame i ≥ 1 shows bins 0…i−1 (video stays at 25 fps). Bars encode spikes per 10 ms bin.", font=F12, fill=MUTED)

    gap, margin, top = 14, 18, 57
    panel_w = (width - 2 * margin - gap) // 2
    label_w = 320
    graph_left_pad, graph_right_pad = 8, 45
    graph_w = panel_w - label_w - graph_left_pad - graph_right_pad - 10
    row_h = 43
    history_n = max(0, min(frame_index, len(bins)))
    for col, path_side in enumerate(("left", "right")):
        x0 = margin + col * (panel_w + gap)
        d.rounded_rectangle((x0, top, x0 + panel_w, STRIP_H - 12), radius=8, fill=PANEL, outline=GRID, width=1)
        color = PATH_COLORS[path_side]
        d.text((x0 + 12, top + 7), f"{path_side.upper()} PATHWAY · {sum(c['side'] == path_side for c in cells)} named cells", font=F14, fill=color)
        group = [c for c in cells if c.get("side") == path_side]
        if len(group) != 4:
            raise ValueError(f"Expected four cells in the {path_side} pathway")
        graph_x0 = x0 + label_w
        graph_x1 = graph_x0 + graph_w
        body_y = top + 34
        # Timeline grid: 0, 0.5, 1.0, 1.5 and 2.0 seconds.
        for k in range(5):
            gx = graph_x0 + round(k * graph_w / 4)
            d.line((gx, body_y, gx, body_y + row_h * 4 - 3), fill=GRID, width=1)
        for row, cell in enumerate(group):
            y0 = body_y + row * row_h
            baseline = y0 + 29
            if row:
                d.line((x0 + 9, y0 - 3, x0 + panel_w - 9, y0 - 3), fill=(238, 238, 233), width=1)
            anat = str(cell.get("anatomical_side", "unknown"))
            anat_label = {"left": "anatomical L", "right": "anatomical R"}.get(anat, f"anatomical {anat}")
            root_id = str(cell["root_id"])
            label = f"{cell['type']} · {anat_label} · {root_id}"
            d.text((x0 + 10, y0 + 1), label, font=F11, fill=INK)
            d.line((graph_x0, baseline, graph_x1, baseline), fill=(185, 187, 181), width=1)
            values = [int(b["cells"][root_id]) for b in bins]
            maxv = max(1, max(values, default=0))
            bw = graph_w / len(bins)
            for k, value in enumerate(values[:history_n]):
                if not value:
                    continue
                bh = max(2, round((value / maxv) * 20))
                bx0 = graph_x0 + k * bw
                d.rectangle((round(bx0), baseline - bh, round(bx0 + bw * .70), baseline - 1), fill=color)
            now = values[history_n - 1] if history_n else 0
            d.text((graph_x1 + 5, y0 + 8), f"{now}", font=F11, fill=color)
        ticks_y = body_y + row_h * 4 + 4
        for k, lab in enumerate(("0", "0.5", "1.0", "1.5", "2.0 s")):
            gx = graph_x0 + round(k * graph_w / 4)
            d.text((gx, ticks_y), lab, font=F11, fill=MUTED, anchor="ma")
        d.text((x0 + 10, STRIP_H - 31), "Spike count / 10 ms bin", font=F11, fill=MUTED)
    return strip


def render_one(seed, odor_side):
    # Verification must pass before either ffmpeg process is started.
    video, relay, bins, cells, _meta = verify_pair(seed, odor_side)
    stream = probe_video(video)
    width, height = int(stream["width"]), int(stream["height"])
    output = REPORTS / f"dp1m-relay-video-s{seed}-{odor_side}.mp4"
    decode_cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    encode_cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height + STRIP_H}", "-r", "25", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "19", str(output)]
    dec = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE)
    frame_bytes = width * height * 3
    try:
        for i in range(201):
            raw = dec.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                raise RuntimeError(f"{video.name}: expected source frame {i}, got {len(raw)} bytes")
            # i=0 is initial zero; i=1 displays spike_counts_per_10ms_bin[0].
            image = Image.frombytes("RGB", (width, height), raw)
            canvas = Image.new("RGB", (width, height + STRIP_H), BG)
            canvas.paste(image, (0, 0))
            canvas.paste(draw_strip(width, relay, bins, cells, i), (0, height))
            enc.stdin.write(canvas.tobytes())
        if dec.stdout.read(1):
            raise RuntimeError(f"{video.name}: source has more than 201 frames")
        dec.stdout.close()
        dec_rc = dec.wait()
        enc.stdin.close()
        enc_rc = enc.wait()
    finally:
        if dec.poll() is None:
            dec.kill(); dec.wait()
        if enc.poll() is None:
            enc.kill(); enc.wait()
    if dec_rc or enc_rc:
        raise RuntimeError(f"ffmpeg failure: decode={dec_rc}, encode={enc_rc}")
    print(f"Saved {output} · 201 frames · 25 fps · source orientation/playback retained")


def main():
    if len(sys.argv) > 1 and sys.argv[1] not in ("--all",):
        raise SystemExit("Usage: python experiments/dp1m_relay_movie.py [--all]")
    # Preflight every available pair before rendering. Missing relay files are
    # reported as pending; no unverified pair is rendered.
    ready = []
    pending = []
    for seed, side in TRIALS:
        try:
            ready.append((seed, side, verify_pair(seed, side)))
        except FileNotFoundError as exc:
            pending.append((seed, side, str(exc)))
    for seed, side, _pair in ready:
        output = REPORTS / f"dp1m-relay-video-s{seed}-{side}.mp4"
        if output.is_file():
            print(f"Already rendered {output}")
        else:
            render_one(seed, side)
    for seed, side, missing in pending:
        print(f"Pending s{seed}-{side}: {missing} is not available; no rendering was done for this pair.")
    if not ready:
        print("No verified relay pairs are ready to render.")


if __name__ == "__main__":
    main()
