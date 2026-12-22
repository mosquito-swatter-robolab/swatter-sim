"""Render the mosquito wingbeat-06 active trajectory using its physical mesh."""
from __future__ import annotations
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/mosquito-wingbeat-06"

def main():
    shared=ROOT/"tools/render_wingbeat_trial.py"
    spec=importlib.util.spec_from_file_location("wingbeat_review_renderer",shared)
    renderer=importlib.util.module_from_spec(spec); spec.loader.exec_module(renderer)
    trajectory=REPORT/"mosquito/active/trajectory.csv"
    summary=REPORT/"mosquito/active/summary.json"
    mesh=REPORT.parent/"mosquito-wingbeat-04/source/reference-wing.obj"
    if not trajectory.is_file() or trajectory.stat().st_size==0: raise FileNotFoundError(trajectory)
    if not summary.is_file(): raise FileNotFoundError(summary)
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"): raise RuntimeError("ffmpeg and ffprobe are required")
    encoder=renderer.choose_encoder(ffmpeg)
    if encoder!="h264_nvenc": raise RuntimeError("NVIDIA h264_nvenc is required for the physical review")
    rows=renderer.load_rows(trajectory)
    renderer.PLAYBACK_SLOWDOWN=5.0
    model,qadr,root_id,joint_ids,wing_ids,floor_id=renderer.configure_model(mesh_path=mesh)
    destination=REPORT/"mosquito/active/body.mp4"
    try:
        count,duration=renderer.encode(rows,"WINGBEAT 06 MOSQUITO ACTIVE | ACTUAL REFERENCE WING MESH",
            destination,model,qadr,joint_ids,root_id,wing_ids,floor_id,renderer.cycle_window(rows),ffmpeg,encoder)
        info=renderer.verify_video(destination,count)
        subprocess.run([ffmpeg,"-v","error","-i",str(destination),"-f","null","-"],capture_output=True,check=True)
    finally:
        del model
    meta={"video":str(destination.relative_to(ROOT)),"renderer":"MuJoCo OpenGL; recorded trajectory states; measured wingbeat-04 reference outline mesh","encoder":encoder,"playback_slowdown":5.0,"frame_count":count,"duration_s":duration,"probe":info,"full_decode_passed":True}
    print(json.dumps(meta,indent=2))

if __name__=="__main__": main()
