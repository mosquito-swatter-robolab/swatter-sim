import json, math, pathlib, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import banana_guard

W, H, FPS = 1440, 820, 25
COND = {"force-left": 101, "force-right": 101, "sham": 101, "odor-left": 201, "odor-right": 201}
CH1, CH2 = ("force-left", "sham", "force-right"), ("odor-left", "odor-right")
RAW = {c: json.loads((ROOT / "reports" / f"banana-dn-probe-{c}.json").read_text())["frames"] for c in COND}

PTS = np.asarray(banana_guard._banana_pts(), float)[:, :2]
FRUIT = {"L": PTS + np.array([0.0, -0.10]), "R": PTS + np.array([0.0, 0.10])}
ALL=np.vstack([np.asarray([f["xyz"] for f in fr],float)[:,:2] for fr in RAW.values()] + list(FRUIT.values()))
CX, CY = (ALL.min(0) + ALL.max(0)) / 2.0
RAD = 0.55 * float(np.max(ALL.max(0) - ALL.min(0)))

BG, FG, GRID, DIM = (18, 20, 24), (232, 234, 238), (48, 52, 62), (110, 115, 128)
CYAN, ORANGE, PN_C = (80, 220, 255), (255, 150, 45), (205, 140, 255)
ORN_L, ORN_R, DNA_C, DNB_C = (255, 105, 105), (110, 170, 255), (255, 195, 70), (105, 230, 150)
FONTS = [p for p in ("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if pathlib.Path(p).exists()]
FONT = lambda sz: ImageFont.truetype(FONTS[0], sz) if FONTS else ImageFont.load_default()
F10, F12, F14, F17 = (FONT(s) for s in (10, 12, 14, 17))


def prep(frames):
    a = {k: np.array([f[k] for f in frames], float) for k in ("t", "yaw", "cmd")}
    a["xyz"], a["pulse"] = np.array([f["xyz"] for f in frames], float)[:, :2], np.array([bool(f["pulse"]) for f in frames])
    cnt = np.array([np.atleast_1d(f["counts"]) for f in frames], float)
    a["orn"] = np.array([np.atleast_1d(f["orn"]) for f in frames], float)
    a["dna"], a["dnb"] = cnt[:, 0:2], cnt[:, 2:4]
    a["c_orn"], a["c_dna"], a["c_dnb"] = np.cumsum(a["orn"], 0), np.cumsum(a["dna"], 0), np.cumsum(a["dnb"], 0)
    a["c_pn"] = np.cumsum([float(np.sum(f["pn"])) for f in frames])
    a["yaw_rel"]=np.degrees(np.unwrap(a["yaw"])-a["yaw"][0])
    a["cmd_rel"]=np.degrees(np.cumsum(a["cmd"]*np.diff(a["t"],prepend=a["t"][0])))
    return a


D = {c: prep(fr) for c, fr in RAW.items()}


def poly(dr, pts, col, wd=1, dash=0):
    for i in range(len(pts) - 1):
        if not dash or (i // dash) % 2 == 0:
            dr.line([pts[i], pts[i + 1]], fill=col, width=wd)


def track(dr, box, t, j, series, t_end, sym=False):
    x0, y0, x1, y1 = box
    dr.rectangle(box, outline=GRID)
    gx = lambda q: x0 + min(t[q], t_end) / t_end * (x1 - x0)
    hi = max([1e-9] + [float(np.max(np.abs(v))) for _, v, _, _ in series])
    py = (lambda v: (y0 + y1) / 2 - v / hi * (y1 - y0) / 2) if sym else (lambda v: y1 - v / hi * (y1 - y0))
    if sym:
        dr.line([(x0, py(0)), (x1, py(0))], fill=GRID)
    for col, v, wd, dash in series:
        poly(dr, [(gx(q), py(v[q])) for q in range(j + 1)], col, wd, dash)


def stats(dr, a, j, px, pw, base, t_end):
    bx0, bx1 = px + 44, px + pw - 6
    gx = lambda q: bx0 + min(a["t"][q], t_end) / t_end * (bx1 - bx0)
    st, cb, rt, yt = base + 26, base + 112, base + 138, base + 198
    dr.text((px + 2, st - 16), "cumulative raw counts (10 ms bins): ORN, PN, DNa15, DNb01", font=F10, fill=DIM)
    track(dr, (bx0, st, bx1, cb), a["t"], j, ((ORN_L, a["c_orn"][:, 0], 1, 0), (ORN_R, a["c_orn"][:, 1], 1, 0), (PN_C, a["c_pn"], 1, 0), (DNA_C, a["c_dna"][:, 0], 1, 0), (DNA_C, a["c_dna"][:, 1], 1, 4), (DNB_C, a["c_dnb"][:, 0], 1, 0), (DNB_C, a["c_dnb"][:, 1], 1, 4)), t_end)
    dr.text((px + 2, rt - 16), "DNa15 raster: baseline 0, tick = count per sampled 10 ms bin", font=F10, fill=DIM)
    for r in range(2):
        by = rt + 10 + r * 22
        dr.line([(bx0, by), (bx1, by)], fill=DIM); dr.text((px + 2, by - 5), "L R"[2 * r], font=F10, fill=DNA_C)
        for q in range(j + 1):
            if a["dna"][q, r] > 0: dr.line([(gx(q), by), (gx(q), by - min(a["dna"][q, r], 3) * 5)], fill=DNA_C, width=2)
    dr.text((px + 2, yt - 16), "relative yaw (deg): command (dashed) vs observed (cyan)", font=F10, fill=DIM)
    track(dr, (bx0, yt, bx1, yt + 42), a["t"], j, ((DIM, a["cmd_rel"], 1, 3), (CYAN, a["yaw_rel"], 2, 0)), t_end, sym=True)
    vals = (("ORN L", a["c_orn"][j, 0], ORN_L), ("ORN R", a["c_orn"][j, 1], ORN_R), ("PN", a["c_pn"][j], PN_C), ("DNa15 L", a["c_dna"][j, 0], DNA_C),
            ("DNa15 R", a["c_dna"][j, 1], DNA_C), ("DNb01 L", a["c_dnb"][j, 0], DNB_C), ("DNb01 R", a["c_dnb"][j, 1], DNB_C))
    for r, (lab, val, ch) in enumerate(vals):
        dr.text((px + 2 + (r % 4) * (pw / 4), yt + 52 + (r // 4) * 15), f"{lab} {val:.0f}", font=F10, fill=ch)
    dr.text((bx1, yt + 67), f"yaw cmd {a['cmd_rel'][j]:+.1f} / obs {a['yaw_rel'][j]:+.1f} deg", font=F10, fill=CYAN, anchor="ra")


class PoseInset:
    def __init__(self, xml_path):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.width = 176
        self.height = 136
        self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), self.width)
        self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), self.height)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.distance = 0.65
        self.cam.azimuth = 120.0
        self.cam.elevation = -25.0
        self.thorax = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        assert self.thorax >= 0
        self._cache = {}

    def get(self, cond, j, qpos):
        from PIL import Image

        assert len(qpos) == self.model.nq
        key = (cond, j)
        if key in self._cache:
            return self._cache[key]
        self.data.qpos[:] = qpos
        self.mj.mj_forward(self.model, self.data)
        self.cam.lookat[:] = self.data.xpos[self.thorax]
        self.renderer.update_scene(self.data, camera=self.cam)
        image = Image.fromarray(self.renderer.render()).copy()
        self._cache[key] = image
        return image

    def close(self):
        renderer = getattr(self, "renderer", None)
        if renderer is not None:
            renderer.close()
            self.renderer = None
inset=PoseInset(ROOT / 'reports' / 'flybody-main' / 'flybody' / 'fruitfly' / 'assets' / 'fruitfly.xml')

def render(conds, k, t_end, odor):
    img = Image.new("RGB", (W, H), BG); dr = ImageDraw.Draw(img)
    m, gap, ptop, ph = 16, 10, 52.0, 450.0
    pw = (W - 2 * m - (len(conds) - 1) * gap) / len(conds)
    s = min(pw, ph) / (2.0 * RAD)
    X0, X1, Y0, Y1 = CX - pw / 2 / s, CX + pw / 2 / s, CY - ph / 2 / s, CY + ph / 2 / s
    dr.text((m, 12), "Chapter 2 - simulated odor, left vs right (0-2.0 s)" if odor else "Chapter 1 - unilateral DNa15 stimulation vs sham (0-1.0 s)", font=F17, fill=FG)
    dr.text((W - m, 15), "MuJoCo Flybody | robot arm OFF - 0.25x - 10 ms bins - no animal present", font=F12, fill=DIM, anchor="ra")
    for i, cond in enumerate(conds):
        a, px = D[cond], m + i * (pw + gap)
        j = min(k, len(a["t"]) - 1)
        sx = lambda x, px=px: px + (x - X0) / (X1 - X0) * pw
        sy = lambda y, px=px: ptop + ph - (y - Y0) / (Y1 - Y0) * ph
        dr.rectangle((px, ptop, px + pw, ptop + ph), outline=GRID)
        [dr.line([(sx(g), ptop), (sx(g), ptop + ph)], fill=GRID) for g in np.linspace(X0, X1, 7)]
        [dr.line([(px, sy(g)), (px + pw, sy(g))], fill=GRID) for g in np.linspace(Y0, Y1, 7)]
        if odor:
            act = "L" if cond == "odor-left" else "R"
            for side in ("L", "R"):
                poly(dr, [(sx(p[0]), sy(p[1])) for p in FRUIT[side]], ORANGE if side == act else DIM, 7 if side == act else 4)
        poly(dr, [(sx(p[0]), sy(p[1])) for p in a["xyz"][: j + 1]], CYAN, 2)
        p, th = a["xyz"][j], a["yaw"][j]
        dr.line([(sx(p[0]), sy(p[1])), (sx(p[0] + 0.012 * math.cos(th)), sy(p[1] + 0.012 * math.sin(th)))], fill=FG, width=3)
        dr.ellipse([sx(p[0]) - 3, sy(p[1]) - 3, sx(p[0]) + 3, sy(p[1]) + 3], fill=FG)
        on = bool(a["pulse"][j])
        dr.text((px + 6, ptop + 5), cond, font=F14, fill=FG); dr.text((px + 6, ptop + 22), f"t = {a['t'][j] * 1000:4.0f} ms", font=F12, fill=FG)
        dr.rectangle((px + pw - 138, ptop + 7, px + pw - 128, ptop + 17), fill=ORANGE if on else GRID)
        dr.text((px + pw - 122, ptop + 5), "pulse in bin" if on else "no pulse", font=F12, fill=ORANGE if on else DIM)
        img.paste(inset.get(cond,j,RAW[cond][j]['qpos']), (int(px+pw-182),int(ptop+ph-142)))
        stats(dr, a, j, px, pw, ptop + ph, t_end)
    return img


def main():
    out = ROOT / "reports" / "banana-dn-probe.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for conds, last, t_end, odor in ((CH1, 100, 1.0, False), (CH2, 200, 2.0, True)):
            for k in list(range(last + 1)) + [last] * FPS:
                proc.stdin.write(render(conds, k, t_end, odor).tobytes())
        proc.stdin.close()
    inset.close()
    if proc.returncode != 0:
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()


