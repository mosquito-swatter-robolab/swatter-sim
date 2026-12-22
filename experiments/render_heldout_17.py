"""Compare the two held-out trajectories and display synchronized cumulative contact."""
import csv
import json
from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

out=Path(__file__).resolve().parents[1]/"reports/landed-fruit-feeding-17"
frames=[]
for arm in ("labrum_zero","head_pitch_minus005"):
    root=out/"solve/103"/arm
    model=mujoco.MjModel.from_xml_path(str(root/"model/landed_fly_apple.xml"))
    data=mujoco.MjData(model)
    mask=np.zeros(45728,dtype=bool)
    with (root/"distal_forces.csv").open() as f:
        for r in csv.DictReader(f):
            if float(r["extension"])>0 and float(r["dist_cm"])<=0 and int(r["efc_address"])>=0 and float(r["force_native"])>1e-9:
                mask[int(r["subtick"])]=True
    cols=[]
    with mujoco.Renderer(model,height=360,width=480) as renderer,(root/f"pose101/brain103_env000/{arm}/qpos_100hz.csv").open() as stream:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX]=0
        for r in csv.DictReader(stream):
            elapsed=float(r["elapsed_s"])
            data.qpos[:]=json.loads(r["full_qpos_json"])
            mujoco.mj_forward(model,data)
            camera=mujoco.MjvCamera();camera.lookat[:]=data.geom("walker/labrum_left_lower_collision").xpos
            camera.distance=.8;camera.azimuth=125;camera.elevation=-12
            renderer.update_scene(data,camera=camera)
            img=Image.fromarray(renderer.render())
            layer=Image.new("RGB",(480,400),"white");layer.paste(img,(0,36))
            draw=ImageDraw.Draw(layer)
            draw.text((8,4),f"Brain 103 | {arm} | {elapsed:.2f} s",fill="black")
            draw.text((8,18),f"Same-solve distal compression: {mask[:round(elapsed/.00005)].sum()*.05:.2f} ms cumulative",fill="black")
            cols.append(np.asarray(layer))
    frames.append(cols)
with imageio.get_writer(out/"heldout103.mp4",fps=25,codec="h264_nvenc",macro_block_size=1) as w:
    for pair in zip(*frames):w.append_data(np.concatenate(pair,axis=1))
