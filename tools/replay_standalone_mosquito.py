"""Replay archived blank-trial yaw commands on the independent SI mosquito MJCF.

This is a transparent reduced-order interface exercise, not an aerodynamic or
biological validation. Lift, forward speed, and yaw-rate servo actuators are
used because this plant has no wing aerodynamics. Root translation and rotation
remain integrated by MuJoCo; no pose is driven.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]
MODEL = PROJECT / "src/swatter/assets/anopheles_coluzzii/model.xml"
ARCHIVE = PROJECT / "reports/dn30-tuning/heldout/base/angle30/s347-blank-r1.json"
REFERENCE = PROJECT / "reports/bedroom-body-replay-01/fly/trajectory.csv"
OUT = PROJECT / "reports/independent-mosquito-body-01"
DT = 0.0002


def load_font(size: int):
    for path in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def save_preview(model: mujoco.MjModel, path: Path) -> dict[str, int]:
    """Render dorsal and oblique views with geometry-ID background masking."""
    model.vis.global_.offwidth = 1000
    model.vis.global_.offheight = 700
    model.vis.rgba.haze[:] = (0.94, 0.95, 0.96, 1.0)
    model.vis.map.znear = 0.0001
    model.vis.map.zfar = 1000.0
    model.mat_rgba[:, 3] = 1.0
    data = mujoco.MjData(model)
    free_joint = next(j for j in range(model.njnt) if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE))
    root_qadr = int(model.jnt_qposadr[free_joint])
    data.qpos[root_qadr:root_qadr+3] = (0, 0, .01)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=640, width=640)
    panels = []
    wing_counts: dict[str, int] = {}
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mosquito_root")
    center = np.asarray(data.xpos[root], dtype=float)
    root_bodies = {root}
    for bid in range(1, model.nbody):
        parent = int(model.body_parentid[bid])
        while parent > 0 and parent not in root_bodies:
            parent = int(model.body_parentid[parent])
        if parent in root_bodies:
            root_bodies.add(bid)
    insect_geoms = {gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) in root_bodies}
    for title, azimuth, elevation in (("Dorsal / top", 90, -85), ("Oblique anatomy", 125, -30)):
        camera = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = center
        camera.distance = .012
        camera.azimuth = azimuth; camera.elevation = elevation
        renderer.update_scene(data, camera=camera)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
        rgb = renderer.render()
        renderer.enable_segmentation_rendering()
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        mask = np.isin(seg[:, :, 0], list(insect_geoms)) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        if title.startswith("Dorsal"):
            for geom_name in ("wing_L_outline", "wing_R_outline"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
                wing_counts[geom_name] = int(np.count_nonzero(mask & (seg[:, :, 0] == gid)))
        rgb[~mask] = (242, 244, 246)
        panel = Image.fromarray(rgb)
        draw = ImageDraw.Draw(panel)
        draw.rounded_rectangle((12, 10, 285, 48), radius=6, fill=(255,255,255), outline=(190,198,204), width=1)
        draw.text((24, 18), title, font=load_font(18), fill=(28,39,48))
        panels.append(panel)
    if any(count == 0 for count in wing_counts.values()):
        renderer.close()
        raise RuntimeError(f"dorsal preview did not resolve both wings by geom ID: {wing_counts}")
    img = Image.new("RGB", (1280, 700), (242,244,246))
    img.paste(panels[0], (0, 60)); img.paste(panels[1], (640, 60))
    draw = ImageDraw.Draw(img)
    draw.text((22, 18), "Anopheles coluzzii | compiled SI MJCF | 1.230 mg", font=load_font(20), fill=(28,39,48))
    draw.text((24, 665), f"Segmentation confirms both wing meshes: left={wing_counts['wing_L_outline']:,} px, right={wing_counts['wing_R_outline']:,} px", font=load_font(15), fill=(45,56,66))
    img.save(path)
    renderer.close()
    return wing_counts


def setup_scene(model: mujoco.MjModel) -> tuple[mujoco.MjModel, int]:
    """Add arm-off bedroom set and neutral camera using the project scene sizes."""
    spec = mujoco.MjSpec.from_file(str(MODEL))
    wb = spec.worldbody
    # Archived fly x=0 is placed 1.10 m to the right of the bedroom origin.
    wb.add_geom(name="room_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(2, 2, .1), pos=(0, 0, 0), rgba=(.83, .85, .87, 1), contype=1, conaffinity=2)
    wb.add_geom(name="bed", type=mujoco.mjtGeom.mjGEOM_BOX, size=(.675, .95, .15), pos=(-1.10, -.25, .30), rgba=(.50, .55, .62, 1), contype=1, conaffinity=2)
    wb.add_geom(name="pillow", type=mujoco.mjtGeom.mjGEOM_BOX, size=(.42, .24, .12), pos=(-1.10, -.86, .62), rgba=(.82, .83, .84, 1), contype=1, conaffinity=2)
    wb.add_geom(name="human_surrogate", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=(.30, .62, .25), pos=(-1.10, -.15, .80), rgba=(.68, .59, .52, 1), contype=1, conaffinity=2)
    wb.add_geom(name="uv_trap", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(.12, .28, 0), pos=(-1.10, 1.30, 1), rgba=(.55, .20, .75, 1), contype=0, conaffinity=0)
    wb.add_geom(name="room_backdrop", type=mujoco.mjtGeom.mjGEOM_BOX, size=(2, .01, 1), pos=(-1.10, 2, 1), rgba=(.92, .93, .94, 1), contype=0, conaffinity=0)
    spec.option.timestep = DT
    spec.option.gravity = (0, 0, -9.81)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.map.zfar = 1000
    spec.visual.rgba.haze = (.94, .95, .96, 1)
    # Recompile with bedroom set; preserve standalone mosquito asset.
    # Enable body/set contacts for the compiled specimen. This changes no
    # masses or inertias; transparent wing meshes may contact the room too.
    for geom in spec.worldbody.find_all("geom"):
        geom_name = str(geom.name or "")
        if geom_name and not geom_name.startswith(("room_", "bed", "pillow", "human_surrogate", "uv_trap", "wing_")):
            geom.contype = 2
            geom.conaffinity = 0
    compiled = spec.compile()
    compiled.opt.gravity[:] = (0, 0, -9.81)
    return compiled, int(mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_BODY, "mosquito_root"))


def main() -> None:
    if not MODEL.is_file():
        raise SystemExit(f"independent model not ready: {MODEL}")
    OUT.mkdir(parents=True, exist_ok=True)
    source = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    frames = source["frames"]
    commands = [float(row["cmd_yaw_rate_rad_s"]) for row in frames[1:]]
    if len(frames) != 201 or len(commands) != 200:
        raise RuntimeError("expected 201 archived frames and 200 interval commands")
    raw_model = mujoco.MjModel.from_xml_path(str(MODEL))
    preview_wing_pixels = save_preview(raw_model, OUT / "static-inspection.png")
    model, root_id = setup_scene(raw_model)
    model.vis.map.znear = .0001
    model.vis.map.zfar = 1000.0
    model.mat_rgba[:, 3] = 1.0
    # Resolve the unique free joint, retaining the asset's explicit body names.
    free_joints = [j for j in range(model.njnt) if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]
    if len(free_joints) != 1:
        raise RuntimeError(f"expected one free root joint, found {len(free_joints)}")
    root_jid = free_joints[0]
    root_id = int(model.jnt_bodyid[root_jid])
    if root_jid < 0:
        raise RuntimeError("free root joint was not attached to a body")
    qadr, dadr = int(model.jnt_qposadr[root_jid]), int(model.jnt_dofadr[root_jid])
    dof = list(range(dadr, dadr + 6))
    mass = float(model.body_subtreemass[root_id])
    data = mujoco.MjData(model)
    data.qpos[qadr:qadr+3] = (0, 0, .01)
    data.qpos[qadr+3:qadr+7] = (1, 0, 0, 0)
    # Start at archived speed and let reduced-order servos act through force.
    mujoco.mj_forward(model, data)
    data.qvel[dof[:3]] = (.10, 0, 0)
    mujoco.mj_forward(model, data)
    group_q = np.array(data.qpos, copy=True)
    group_v = np.array(data.qvel, copy=True)
    xml_vis = model.vis
    del xml_vis
    OUT.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=720, width=1280)
    # Close-up dynamic camera keeps the insect visible in the review render.
    camera = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0, 0, .01); camera.distance = .012
    camera.azimuth = 90; camera.elevation = 42
    # Static preview frames plus 10 Hz checkpoints; video is intentionally simple.
    rows: list[list[float | int | bool]] = []
    contact_time = None
    contact_names = {i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)}
    room_ids = {i for i, n in contact_names.items() if n in {"room_floor", "ground", "bed", "pillow", "human_surrogate"}}
    lift = mass * 9.81
    speed_kp = mass * 30.0
    # Approximate whole-subtree yaw inertia about its current center of mass.
    root_inertia_z = max(float(model.body_inertia[root_id][2]), 1e-12)
    yaw_inertia = root_inertia_z
    for bid in range(1, model.nbody):
        ancestor = int(model.body_parentid[bid])
        while ancestor > 0 and ancestor != root_id:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor != root_id:
            continue
        local_i = np.diag(np.asarray(model.body_inertia[bid], dtype=float))
        rot = np.asarray(data.ximat[bid]).reshape(3, 3)
        iz_world = float((rot @ local_i @ rot.T)[2, 2])
        offset = np.asarray(data.xipos[bid])[:2] - np.asarray(data.subtree_com[root_id])[:2]
        yaw_inertia += iz_world + float(model.body_mass[bid]) * float(offset @ offset)
    yaw_kp = max(yaw_inertia, 1e-15) * 30.0
    torque_cap = max(yaw_kp * 4, 1e-9)
    def sample(t: float, ci: int):
        quat = data.qpos[qadr+3:qadr+7].copy()
        yaw = math.atan2(2*(quat[0]*quat[3]+quat[1]*quat[2]), 1-2*(quat[2]**2+quat[3]**2))
        omega = data.qvel[dadr+3:dadr+6].copy()
        yaw_rate = omega[2]
        rows.append([t, ci, commands[ci], *[float(v) for v in data.qpos[qadr:qadr+3]], *[float(v) for v in quat], *[float(v) for v in omega], yaw_rate, yaw, any(int(data.contact[k].geom1) in room_ids or int(data.contact[k].geom2) in room_ids for k in range(data.ncon))])
    sample(0, 0)
    image_frames = []
    for k in range(10000):
        ci = min(k // 50, 199)
        cmd = commands[ci]
        # Wingbeat-averaged external wrench proxy. No pose or qvel state reset.
        velocity = data.qvel[dadr:dadr+3]
        yaw_rate = float(data.qvel[dadr+5])
        q = data.qpos[qadr+3:qadr+7]
        actual_yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
        desired_v = np.array((.10*math.cos(actual_yaw), .10*math.sin(actual_yaw), 0.0))
        force = np.array((speed_kp*(desired_v[0]-float(velocity[0])), speed_kp*(desired_v[1]-float(velocity[1])), lift))
        force[:2] = np.clip(force[:2], -lift, lift)
        torque = np.array((0., 0., max(-torque_cap, min(torque_cap, yaw_kp*(cmd-yaw_rate)))))
        data.qfrc_applied[:] = 0
        # Apply external loads at the full insect's COM to avoid artificial
        # pitch/roll moments caused by using the root body's local COM.
        mujoco.mj_applyFT(model, data, force, torque, data.subtree_com[root_id], root_id, data.qfrc_applied)
        data.xfrc_applied[:] = 0
        mujoco.mj_step(model, data)
        for ci_contact in range(data.ncon):
            c = data.contact[ci_contact]
            if contact_time is None and (int(c.geom1) in room_ids or int(c.geom2) in room_ids):
                contact_time = (k + 1) * DT
        if (k + 1) % 50 == 0:
            sample((k+1)*DT, min((k+1)//50-1, 199))
        if (k + 1) % 400 == 0 or k == 0:
            camera.lookat[:] = data.xpos[root_id]
            renderer.update_scene(data, camera=camera)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
            rgb = renderer.render()
            renderer.enable_segmentation_rendering()
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            insect_ids = [gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) == root_id or int(model.body_parentid[int(model.geom_bodyid[gid])]) == root_id]
            mask = np.isin(seg[:, :, 0], insect_ids) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            rgb[~mask] = (242, 244, 246)
            image_frames.append(Image.fromarray(rgb))
    renderer.close()
    # Passive gravity sanity: same initial state, all reduced-order control off.
    passive = mujoco.MjData(model)
    passive.qpos[:] = group_q
    passive.qvel[:] = group_v
    passive.qvel[dof] = 0
    passive.qpos[qadr+2] = 1.0
    mujoco.mj_forward(model, passive)
    passive_z0 = float(passive.qpos[qadr+2])
    for _ in range(100):
        mujoco.mj_step(model, passive)
    passive_z = float(passive.qpos[qadr+2])
    passive_check = {"control": "off; zero initial linear/angular velocity", "duration_s": .02, "initial_z_m": passive_z0, "final_z_m": passive_z, "drop_m": passive_z0-passive_z, "ballistic_expected_drop_m": .5*9.81*.02**2, "gravity_m_s2": -9.81, "passed": .00190 < passive_z0-passive_z < .00203}
    if not passive_check["passed"]:
        raise RuntimeError(f"passive gravity sanity failed: {passive_check}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["sim_time_s","command_index","cmd_yaw_rate_rad_s","x_m","y_m","z_m","quat_w","quat_x","quat_y","quat_z","omega_x_rad_s","omega_y_rad_s","omega_z_rad_s","actual_yaw_rate_rad_s","yaw_rad","room_contact"]); w.writerows(rows)
    summary = {"kind":"independent_anopheles_coluzzii_si_model", "model":str(MODEL.relative_to(PROJECT)), "archive":str(ARCHIVE.relative_to(PROJECT)), "archive_frames":len(frames), "interval_commands":len(commands), "duration_s":2.0, "physics_dt_s":DT, "command_hold_s":.01, "command_indexing":"frames[1:] archive yaw command, zero-order hold for 50 x 0.2 ms steps", "identical_input_commands":commands, "input_sha256":__import__("hashlib").sha256(json.dumps(commands,separators=(",",":")).encode()).hexdigest(), "target_robot_brain_or_online_stimulus":False, "pose_driving":False, "actuation":"wingbeat-averaged reduced-order external force/torque; lift=mass*g, forward-speed servo kp=30/s tracking 0.10 m/s along actual heading, yaw-rate servo kp=30/s; all wrenches through full-subtree COM; interface-only, not aerodynamic", "servo_time_constant_s":1/30, "compiled_root_subtree_mass_kg":mass, "compiled_root_inertia_kg_m2":[float(v) for v in model.body_inertia[root_id]], "effective_subtree_yaw_inertia_kg_m2":yaw_inertia, "initial_xyz_m":[0,0,.01], "bedroom_origin_mapping":"archived x=0 is world x=0, 1.10 m to the right of bedroom origin at x=-1.10 m; bedroom boxes follow bedroom_demo constants; arms absent", "first_room_contact_time_s":contact_time, "actual_omega_recorded":"body-frame angular velocity omega_x/y/z and omega_z yaw-rate proxy in trajectory.csv", "passive_gravity_sanity":passive_check, "reference_csv":str(REFERENCE.relative_to(PROJECT)), "render":"review.mp4; enlarged 3D model and paired XY plot against archived FlyBody reference", "render_encoder":"FFmpeg h264_nvenc", "preview":"static-inspection.png", "preview_visible_wing_pixels":preview_wing_pixels}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # Composite a review movie with synchronized XY traces and actual rendered body.
    ref=[]
    with REFERENCE.open(newline="",encoding="utf-8-sig") as f: ref=list(csv.DictReader(f))
    ref_end = ref[-1]
    fly_end = {"x_m":float(ref_end["x_m"]),"y_m":float(ref_end["y_m"]),"yaw_rad":float(ref_end["yaw_rad"])}
    mosquito_end = {"x_m":float(rows[-1][3]),"y_m":float(rows[-1][4]),"yaw_rad":float(rows[-1][14])}
    summary["comparison"] = {"flybody_reference_endpoint":fly_end,"independent_model_endpoint":mosquito_end,"endpoint_delta_independent_minus_fly_m":[mosquito_end["x_m"]-fly_end["x_m"],mosquito_end["y_m"]-fly_end["y_m"]],"flybody_final_yaw_rad":fly_end["yaw_rad"],"independent_final_yaw_rad":mosquito_end["yaw_rad"],"yaw_delta_rad":mosquito_end["yaw_rad"]-fly_end["yaw_rad"]}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    all_x = [float(r[3]) for r in rows] + [float(r["x_m"]) for r in ref]
    all_y = [float(r[4]) for r in rows] + [float(r["y_m"]) for r in ref]
    xmin,xmax=min(all_x),max(all_x); ymin,ymax=min(all_y),max(all_y)
    xpad=max(.01,(xmax-xmin)*.08); ypad=max(.008,(ymax-ymin)*.12)
    xlo,xhi=xmin-xpad,xmax+xpad; ylo,yhi=ymin-ypad,ymax+ypad
    plot_frames=[]
    for idx, body_img in enumerate(image_frames):
        t=min(idx*.08,2.0)
        ir=min(round(t/.01),len(rows)-1); fr=min(round(t/.01),len(ref)-1)
        canvas=Image.new("RGB",(1280,960),(248,249,250)); body_img.thumbnail((1260,690),Image.Resampling.LANCZOS); canvas.paste(body_img,((1280-body_img.width)//2,10))
        draw=ImageDraw.Draw(canvas); draw.text((24,710),"Standalone independent SI mosquito | interface-only reduced-order actuation",font=load_font(22),fill=(25,35,45))
        draw.text((24,748),f"t={t:.2f}s  command={rows[ir][2]:+.3f}rad/s  actual omega_z={rows[ir][13]:+.3f}rad/s",font=load_font(18),fill=(40,50,60))
        # XY panel common bounds, meters and equal aspect approximation.
        x0,y0,x1,y1=90,800,1190,930; draw.rectangle((x0,y0,x1,y1),fill=(255,255,255),outline=(190,198,205),width=2)
        # One shared meter-per-pixel scale includes both complete trajectories.
        scale=min((x1-x0)/(xhi-xlo),(y1-y0)/(yhi-ylo))
        cx,cy=(xlo+xhi)/2,(ylo+yhi)/2
        pxmid,pymid=(x0+x1)/2,(y0+y1)/2
        def xy(x,y): return (pxmid+(float(x)-cx)*scale,pymid-(float(y)-cy)*scale)
        for tick in range(5):
            xv=xlo+(xhi-xlo)*tick/4; yv=ylo+(yhi-ylo)*tick/4
            xp=pxmid+(xv-cx)*scale; yp=pymid-(yv-cy)*scale
            draw.line((xp,y0,xp,y1),fill=(232,235,238),width=1)
            draw.line((x0,yp,x1,yp),fill=(232,235,238),width=1)
            draw.text((xp-20,y1+2),f"{xv:.2f}",font=load_font(11),fill=(90,98,106))
            draw.text((x0-43,yp-7),f"{yv:.2f}",font=load_font(11),fill=(90,98,106))
        for values,color,n in ((rows[:ir+1],(205,82,45),"independent mosquito"),(ref[:fr+1],(35,110,185),"FlyBody archived reference")):
            pts=[xy(v[3],v[4]) for v in values] if color==(205,82,45) else [xy(float(v["x_m"]),float(v["y_m"])) for v in values]
            if len(pts)>1: draw.line(pts,fill=color,width=4)
            if pts: draw.ellipse((pts[-1][0]-6,pts[-1][1]-6,pts[-1][0]+6,pts[-1][1]+6),fill=color)
        draw.text((100,806),"XY trajectory (m); shared equal scale",font=load_font(14),fill=(30,40,50)); draw.text((100,940),"FlyBody",font=load_font(15),fill=(35,110,185)); draw.text((200,940),"Independent body",font=load_font(15),fill=(205,82,45)); draw.text((1140,940),"x [m] →",font=load_font(14),fill=(50,60,70)); draw.text((18,835),"y [m]",font=load_font(13),fill=(50,60,70))
        plot_frames.append(canvas)
    # Generate silent video from PNG frames through ffmpeg NVENC.
    frame_dir=OUT/".frames"; frame_dir.mkdir(exist_ok=True)
    for i,im in enumerate(plot_frames): im.save(frame_dir/f"frame_{i:04d}.png")
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg: raise RuntimeError("ffmpeg is required for review render")
    subprocess.run([ffmpeg,"-y","-hide_banner","-loglevel","error","-framerate","12.5","-i",str(frame_dir/"frame_%04d.png"),"-c:v","h264_nvenc","-pix_fmt","yuv420p",str(OUT/"review.mp4")],check=True)
    shutil.rmtree(frame_dir)
    print(json.dumps({"samples":len(rows),"mass_kg":mass,"passive":passive_check,"contact":contact_time,"output":str(OUT)},indent=2))


if __name__ == "__main__":
    main()
