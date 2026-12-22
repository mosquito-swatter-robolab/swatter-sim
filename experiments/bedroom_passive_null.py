"""Passive FlyBody bedroom null: fixed neutral flight, no target cues."""
from __future__ import annotations

import csv, json, math, os, sys, time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "reports" / "upstream-odor-navigation"
OUT = PROJECT / "reports" / "bedroom-passive-null-01"


def ellipsoid_surface_distance(point, center, radii):
    """Exact shortest Euclidean distance to axis-aligned ellipsoid surface."""
    import numpy as np
    q = np.abs(np.asarray(point, float) - center)
    a2 = np.asarray(radii, float) ** 2
    if np.sum(q*q/a2) < 1e-24:
        return float(np.min(radii))
    # Lagrange multiplier; outside root is nonnegative, inside root is above
    # the singular lower bound and gives the nearest surface point.
    def f(lam): return np.sum((np.asarray(radii)*q/(lam+a2))**2) - 1
    lo = 0.0 if np.sum(q*q/a2) >= 1 else -float(np.min(a2)) + 1e-12
    hi = max(float(np.linalg.norm(q)*max(radii)), 1.0)
    while f(hi) > 0: hi *= 2
    for _ in range(100):
        mid = (lo+hi)/2
        if f(mid) > 0: lo = mid
        else: hi = mid
    lam = (lo+hi)/2
    nearest = a2*q/(lam+a2)
    return float(np.linalg.norm(nearest-q))


def main():
    import numpy as np
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.append(str(PROJECT / ".venv" / "Lib" / "site-packages"))
    sys.path.insert(0, str(UPSTREAM / "src"))
    sys.path.insert(0, str(PROJECT / "tools"))
    import tensorflow.python.framework.type_spec as legacy_type_spec
    sys.modules.setdefault("tensorflow.python.framework.type_spec_registry", legacy_type_spec)
    import mundo_abierto_env
    from bedroom_public_scene import install_scene
    from janelia_policy import load_policy
    install_scene(mundo_abierto_env)
    from mundo_abierto_env import Cuerpo, Fantasma, CTRL_DT, BODY_PITCH, quat_heading

    seed = 0
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception: pass
    start_wall = time.time()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    body = Cuerpo(food_positions=())  # no food geometry, reward, or predator
    ph = body.physics
    # Spawn in the existing room above the bed, facing +X. The host surrogate
    # is centered at bedroom local x=0 (world x=-110 cm), y=-15 cm.
    start = np.array([-20.0, 0.0, 30.0])
    yaw = 0.0
    body.walker.set_pose(ph, start, quat_heading(yaw, -BODY_PITCH))
    body.walker.set_velocity(ph, np.array([0., 0., 0.]))
    ph.forward()
    policy = load_policy("flight")
    ghost = Fantasma(start[:2], yaw, start[2], pitch_deg=-BODY_PITCH)
    rows, frames, contact_events = [], [], []
    duration = 10.0
    n = int(round(duration / CTRL_DT))
    model = ph.model
    gid_names = {i: model.id2name(i, "geom") for i in range(model.ngeom)}
    fly_geom_ids = [i for i, name in gid_names.items() if name and name.startswith("walker/") and "wing" not in name]
    protected_id = next((i for i,nm in gid_names.items() if nm == "bedroom_protected_zone"), None)
    host_id = next((i for i,nm in gid_names.items() if nm == "bedroom_human_surrogate"), None)
    if not fly_geom_ids or protected_id is None or host_id is None:
        raise RuntimeError(f"compiled geom selection failed: walker={fly_geom_ids}, protected={protected_id}, host={host_id}")
    host_center = np.asarray(model.geom_pos[host_id], float).copy()
    host_radii = np.asarray(model.geom_size[host_id], float).copy()
    video_path = OUT / "passive-null.mp4"
    writer = imageio.get_writer(video_path, fps=25, codec="libx264")
    frame_stride = max(1, int(round(1/(25*CTRL_DT))))
    try:
        for i in range(n):
            t = i * CTRL_DT
            ref = ghost.futuro(6, CTRL_DT, 12.0, 0.0, z_rate=0.0)
            act = policy(body.obs_volar(ref))
            ctrl = body.ctrl_base()
            body.alas_volando(ctrl, act[:11], act[11])
            body.patas_retraidas(ctrl)
            body.paso(ctrl)
            pos, quat = body.pose()
            dist = ellipsoid_surface_distance(pos, host_center, host_radii)
            contacts = []
            for j in range(ph.data.ncon):
                c = ph.data.contact[j]
                a, b = int(c.geom1), int(c.geom2)
                an, bn = gid_names.get(a), gid_names.get(b)
                if (a in fly_geom_ids or b in fly_geom_ids) and (a == host_id or b == host_id or a == protected_id or b == protected_id):
                    item = {"geom1_id":a,"geom1":an,"geom2_id":b,"geom2":bn,"distance_m":float(c.dist)}
                    contacts.append(item)
                    key=(a,b)
                    if not contact_events or contact_events[-1]["pair"] != key or contact_events[-1]["last_time_s"] < t-CTRL_DT*1.5:
                        contact_events.append({"pair":key,"first_time_s":t,"last_time_s":t,"geom1":an,"geom2":bn})
                    else: contact_events[-1]["last_time_s"] = t
            rows.append([t,*pos.tolist(),*quat.tolist(),dist,int(protected_id is not None and any(protected_id in (c["geom1_id"],c["geom2_id"]) for c in contacts)),json.dumps(contacts,separators=(",",":"))])
            if i % frame_stride == 0:
                img = Image.fromarray(body.render("bedroom_overview", 960, 640))
                d = ImageDraw.Draw(img)
                d.rectangle((8,8,435,55), fill=(255,255,255))
                d.text((18,16),f"Passive null | t={t:.2f}s | no target cues | no robot",fill=(25,25,25))
                writer.append_data(np.asarray(img))
    finally: writer.close()
    with (OUT/"trajectory.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["sim_time_s","root_x_cm","root_y_cm","root_z_cm","quat_w","quat_x","quat_y","quat_z","root_to_surrogate_ellipsoid_surface_cm","protected_zone_contact","fly_body_geom_contacts_json"]); w.writerows(rows)
    elapsed=time.time()-start_wall
    min_dist=min(r[8] for r in rows)
    host_contact_samples=sum(any(c['geom1_id']==host_id or c['geom2_id']==host_id for c in json.loads(r[10])) for r in rows)
    protected_contact_samples=sum(r[9] for r in rows)
    summary={"experiment":"bedroom-passive-null-01","classification":"passive geometry smoke test; neutral reference policy, not matched sensory ablation","seed":seed,"start_utc":start_utc,"duration_requested_s":duration,"duration_simulated_s":rows[-1][0]+CTRL_DT,"wall_duration_s":elapsed,"samples":len(rows),"controller":"upstream Janelia pretrained flight policy; artificial start; constant 12 cm/s +X reference, zero yaw rate; no sensory feedback to reference","brain":"not instantiated; no olfactory, gustatory, looming, or reward signals","food_target_cues":"none; food_positions empty and no food geom","human_surrogate":"inert existing bedroom_public_scene ellipsoid; no directed cue or reward","robot":False,"closest_root_to_surrogate_surface_cm":min_dist,"surrogate_ellipsoid_geom_id":host_id,"surrogate_ellipsoid_center_cm":host_center.tolist(),"surrogate_ellipsoid_radii_cm":host_radii.tolist(),"actual_fly_body_geom_ids":fly_geom_ids,"fly_to_surrogate_contact_samples":host_contact_samples,"surrogate_contact_events":[e for e in contact_events if host_id in e['pair']],"protected_zone_geom_id":protected_id,"protected_zone_contact_samples":protected_contact_samples,"protected_zone_contact_events":[e for e in contact_events if protected_id in e['pair']],"video":"passive-null.mp4","trajectory":"trajectory.csv","notes":"Root point-to-ellipsoid shortest surface distance is exact for axis-aligned ellipsoid. Each tick queries compiled walker geom IDs against the surrogate and protected-zone MuJoCo geom IDs; wings excluded upstream from collision as configured."}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/"settings.json").write_text(json.dumps({"seed":seed,"simulator":"existing upstream mundo_abierto_env.Cuerpo + bedroom_public_scene","scene_geometry":"existing scene; no modifications","start_root_cm":start.tolist(),"flight_duration_s":duration,"reference_speed_cm_s":12,"reference_yaw_rate_rad_s":0,"human_cues":False,"target_cues":False,"food_positions":[],"robot":False,"render":"MuJoCo bedroom_overview 960x640, libx264"},indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
