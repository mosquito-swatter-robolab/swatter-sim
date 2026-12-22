"""Near-field closed-loop FlyWire DN validation; one independent trial per process."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
for _p in (ROOT, EXP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DT_S = 0.010
GAP_DT_S = 0.002
DURATION_S = 2.0
THRESHOLD_M = 0.020
SPEED_M_S = 0.10
SOURCE_RANGE_M = 0.05
ANTENNA_SPAN_M = 0.0006
LAMBDA_M = 0.12
DEFAULT_ANGLE_DEG = 60
MANIFEST_SHA256 = "3f7a5f95c3461bcea40fd3e026cb6cca2d0d8b168b9de6901be0d925c1554511"
START = np.array([-0.05, 0.0, 1.4])
SIDES = ("left", "right")
CONDITIONS = ("left", "right", "blank")
ORN_TYPES = ("ORN_DM1", "ORN_DM4", "ORN_DP1m", "ORN_DM2", "ORN_VA2", "ORN_VM2")
PN_TYPES = tuple(f"{name.removeprefix('ORN_')}_{suffix}" for name in ORN_TYPES
                 for suffix in ("adPN", "lPN", "vPN", "lvPN", "ilPN"))
MANIFEST = ROOT / "reports" / "radial-blank" / "screen" / "frozen-selection.json"
OUT = ROOT / "reports" / "near-field-validation" / "dn"


def _sha_json(value: Any) -> str:
    import hashlib
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _manifest() -> dict[str, Any]:
    # Reuse the established frozen-pool loader used by radial_blank_flight.
    import radial_blank_flight
    data = radial_blank_flight._read_manifest()
    digest = _sha_json({k: v for k, v in data.items() if k != "manifest_sha256"})
    if data.get("status") != "frozen" or data.get("manifest_sha256") != digest:
        raise ValueError("frozen DN selection missing or hash mismatch")
    if digest != MANIFEST_SHA256:
        raise ValueError("frozen DN selection differs from precommitted manifest digest")
    if data.get("selected_types") != ["DNbe001", "DNge133"]:
        raise ValueError("unexpected frozen DN selection")
    return data


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _close(fly: Any) -> None:
    env = getattr(fly, "env", getattr(fly, "_env", None))
    close = getattr(env, "close", None)
    if callable(close):
        try: close()
        except Exception: pass


def _sample_pair(xyz: np.ndarray, yaw: float, source: np.ndarray) -> tuple[float, float]:
    lateral = np.asarray([-math.sin(yaw), math.cos(yaw), 0.0], dtype=float)
    half = ANTENNA_SPAN_M * 0.5
    xyz, source = np.asarray(xyz, float), np.asarray(source, float)
    return tuple(float(math.exp(-float(np.linalg.norm(xyz + sign*lateral*half-source))/LAMBDA_M))
                 for sign in (1.0, -1.0))


def run_trial(seed: int, condition: str, replicate: int = 1, angle_deg: int = DEFAULT_ANGLE_DEG) -> dict[str, Any]:
    import banana_connectome as connectome
    import dn_reversal
    import flybody_wing
    import flywire783
    import virtual_gas
    from antenna_steering import AntennaSteering
    from banana_choice_gap import signed_surface_gap

    frozen = _manifest()
    np.random.seed(seed)
    if angle_deg not in (30, 60):
        raise ValueError("angle magnitude must be 30 or 60 degrees")
    angle_rad = math.radians(angle_deg)
    # Positive y is fly-left at yaw zero; angle is relative to forward (+x).
    side_sign = 1.0 if condition == "left" else -1.0
    source = START + SOURCE_RANGE_M * np.array([math.cos(angle_rad),
                                                 side_sign * math.sin(angle_rad), 0.0]) if condition != "blank" else None
    score_points = {"left": START + SOURCE_RANGE_M * np.array([math.cos(angle_rad), math.sin(angle_rad), 0.0]),
                    "right": START + SOURCE_RANGE_M * np.array([math.cos(angle_rad), -math.sin(angle_rad), 0.0])}
    brain = flywire783.Brain(str(ROOT), seed, orn_types=ORN_TYPES)
    fly = flybody_wing.Fly(str(ROOT), START.copy(), 0.0)
    decoder = AntennaSteering()
    ids, _, _, _ = dn_reversal._metadata()
    ix_by_id = {rid: i for i, rid in enumerate(ids)}
    dn_indices = {name: {side: np.array([ix_by_id[rid] for rid in frozen["selected_ids"][name][side]], dtype=int)
                         for side in SIDES} for name in frozen["selected_types"]}
    orn_l = np.concatenate([brain.type_indices[n][brain.sides[brain.type_indices[n]] == "left"] for n in ORN_TYPES])
    orn_r = np.concatenate([brain.type_indices[n][brain.sides[brain.type_indices[n]] == "right"] for n in ORN_TYPES])
    pn_indices = {n: {side: brain.type_indices.get(n, np.empty(0, dtype=int))[
        brain.sides[brain.type_indices.get(n, np.empty(0, dtype=int))] == side] for side in SIDES} for n in PN_TYPES}
    pn_indices = {n: v for n, v in pn_indices.items() if v["left"].size and v["right"].size}
    xyz, yaw = np.asarray(fly.pos(), float).reshape(3), float(fly.yaw())
    if not np.allclose(xyz, START, atol=1e-6) or abs(yaw) > 1e-6:
        raise RuntimeError(f"Flybody spawn differs from requested pose: {xyz}, {yaw}")
    previous = xyz.copy()
    minimum = {s: float(np.linalg.norm(xyz - p)) for s, p in score_points.items()}
    entries = {s: (0.0 if d <= THRESHOLD_M else None) for s, d in minimum.items()}
    frames: list[dict[str, Any]] = []
    status = "running"
    label = f"s{seed}-{condition}-r{replicate}"
    trial_out = OUT / f"angle{angle_deg}"
    out, log = trial_out / f"{label}.json", trial_out / f"{label}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log_angle = "none" if condition == "blank" else f"{angle_deg*side_sign:g}"
    log.write_text(f"experiment=near-field-dn trial={label} seed={seed} condition={condition} replicate={replicate} "
                   f"start_xyz_m={START.tolist()} initial_yaw_rad=0 source_xyz_m={None if source is None else source.tolist()} "
                   f"source_distance_m={'none' if source is None else '0.05'} source_angle_deg={log_angle} "
                   "speed_m_s=0.1 duration_s=2.0\n", encoding="utf-8")

    encoder = {"function": "virtual_gas.encode_sensor_pair", "sensor_units": "dimensionless normalized synthetic intensity (not ppm)",
               "plume": "two antenna tips separated by 0.0006m; exp(-3D antenna-tip distance / 0.12m)",
               "inputs": "left/right virtual antenna tip only; source pose and identity not provided to steering",
               "equations": {"mean": "(L+R)/2", "base_hz": "20 + (180-20)*clip(mean/0.55,0,1)",
                             "contrast": "(L-R)/(L+R+1e-12)", "drive": "clip(contrast*220,-1,1)",
                             "left_rate_hz": "clip(base*(1+drive),20,180)", "right_rate_hz": "clip(base*(1-drive),20,180)"},
               "constants": {"antenna_sep_m": ANTENNA_SPAN_M, "plume_scale_m": LAMBDA_M,
                             "concentration_sat": connectome.CONCENTRATION_SAT, "contrast_gain": connectome.CONTRAST_GAIN,
                             "rate_min_hz": connectome.RATE_MIN_HZ, "rate_max_hz": connectome.RATE_MAX_HZ}}

    def payload(st: str) -> dict[str, Any]:
        reached = [(s, t) for s, t in entries.items() if t is not None]
        first_t = min((t for _, t in reached), default=None)
        first_side = next((s for s, t in reached if t == first_t), None)
        if condition == "blank": outcome = "blank_no_entry" if first_t is None else "blank_scoring_entry"
        elif first_t is None: outcome = "no_entry"
        else: outcome = "target_first" if first_side == condition else "other_side_first"
        return {"schema_version": 1, "experiment_id": "near-field-dn", "trial_id": label, "seed": seed,
                "replicate": replicate, "condition": condition, "status": st,
                "metadata": {"dt_s": DT_S, "duration_limit_s": DURATION_S, "interpolation_dt_s": GAP_DT_S,
                  "threshold_m": THRESHOLD_M, "speed_m_s": SPEED_M_S, "start_xyz_m": START.tolist(), "initial_yaw_rad": 0.0,
                  "source_xyz_m": None if source is None else source.tolist(), "source_angle_deg": None if source is None else float(angle_deg*side_sign),
                  "source_range_m": SOURCE_RANGE_M, "scoring_points_xyz_m": {k:v.tolist() for k,v in score_points.items()},
                  "odor_decay_length_m": LAMBDA_M, "antenna_span_m": ANTENNA_SPAN_M,
                  "scoring_geometry": f"3D center distance to symmetric point targets at +/-{angle_deg}deg and 0.05m; entry <=0.02m",
                  "robot": "off", "forced_dn_spikes": False, "sensor_encoder": encoder,
                  "orn_types_recorded": list(ORN_TYPES), "pn_types_recorded": list(pn_indices),
                  "frozen_candidate_order": frozen["selected_types"], "frozen_candidate_ids": frozen["selected_ids"],
                  "frozen_scales": frozen.get("scales", {}), "frozen_manifest_sha256": frozen["manifest_sha256"],
                  "decoder": {"class": "AntennaSteering", "tau_s": decoder.tau, "gain": decoder.gain, "limit_rad_s": decoder.limit,
                              "input": "sum of selected per-type bilateral DN mean spike counts per 10ms bin; no gain scaling"},
                  "frame_key_legend": {"dn_type_means": "per-cell mean spike counts/bin for left,right selected DN population",
                    "dn_type_scaled": "same means divided by frozen manifest scale", "pool_LR": "sum of selected types by side",
                    "decoder_input": "pool_LR passed directly into decoder", "orn_rate_lr_hz": "mean observed ORN spikes/s/cell",
                    "pn_type_means": "per-cell mean spike counts/bin by bilateral PN type", "neural_input_common_contrast": "mean ORN rate and normalized left-right difference"}},
                "result": {"entry_time_s": first_t, "entry_time_s_by_side": entries, "first_entry_side": first_side,
                  "minimum_distance_m": minimum, "outcome": outcome, "expected_frames": 201, "recorded_frames": len(frames),
                  "complete": st == "duration_reached" and len(frames) == 201}, "frames": frames}

    try:
        sensors = (0.0, 0.0) if source is None else _sample_pair(xyz, yaw, source)
        rates = virtual_gas.encode_sensor_pair(*sensors)
        frames.append({"t_s":0.0,"xyz_m":xyz.tolist(),"yaw_rad":yaw,"command_rad_s":0.0,"cmd_yaw_rate_rad_s":0.0,
          "left_distance_m":float(np.linalg.norm(xyz-score_points["left"])),"right_distance_m":float(np.linalg.norm(xyz-score_points["right"])),
          "sensor_raw_normalized_lr":list(sensors),"rates_applied_hz_lr":list(rates),"orn_rate_lr_hz":[0.0,0.0],
          "pn_type_means":{n:[0.0,0.0] for n in pn_indices},"dn_type_means":{n:[0.0,0.0] for n in frozen["selected_types"]},
          "dn_type_scaled":{n:[0.0,0.0] for n in frozen["selected_types"]},"pool_LR":[0.0,0.0],"decoder_input":[0.0,0.0],
          "neural_input_common_contrast":[0.0,0.0]})
        _atomic(out,payload(status))
        steps = int(round(DURATION_S/DT_S))
        for step in range(1, steps+1):
            sensors = (0.0,0.0) if source is None else _sample_pair(xyz,yaw,source)
            # Blank means no odor input (zero antenna concentration); preserve model's spontaneous activity.
            rates = virtual_gas.encode_sensor_pair(*sensors)
            before = np.asarray(brain.monitor.count,dtype=np.int64).copy()
            brain.step(*rates,ms=10,read_orn=True)
            delta = np.asarray(brain.monitor.count,dtype=np.int64)-before
            orn_l_counts, orn_r_counts = delta[orn_l], delta[orn_r]
            dn_means, dn_scaled, pool = {}, {}, [0.0,0.0]
            for name in frozen["selected_types"]:
                means = [float(np.mean(delta[dn_indices[name][s]])) for s in SIDES]
                dn_means[name]=means
                dn_scaled[name]=[means[i]/float(frozen.get("scales",{}).get(name,1.0)) for i in range(2)]
                pool[0]+=dn_scaled[name][0]; pool[1]+=dn_scaled[name][1]
            pn_means={n:[float(np.mean(delta[pn_indices[n][s]])) for s in SIDES] for n in pn_indices}
            cmd=float(decoder.step([pool[0]],[pool[1]],1.0,DT_S))
            fly.advance(SPEED_M_S,cmd,DT_S)
            new_xyz=np.asarray(fly.pos(),float).reshape(3)
            for sub in range(1,int(round(DT_S/GAP_DT_S))+1):
                fraction=sub/int(round(DT_S/GAP_DT_S)); point=previous+(new_xyz-previous)*fraction
                t=(step-1)*DT_S+fraction*DT_S
                for side,target in score_points.items():
                    d=float(np.linalg.norm(point-target)); minimum[side]=min(minimum[side],d)
                    if entries[side] is None and d<=THRESHOLD_M: entries[side]=t
            ol=float(np.mean(orn_l_counts))/(DT_S); orate=float(np.mean(orn_r_counts))/(DT_S)
            common=(ol+orate)/2; contrast=(ol-orate)/(ol+orate+1e-12)
            frames.append({"t_s":step*DT_S,"xyz_m":new_xyz.tolist(),"yaw_rad":float(fly.yaw()),"command_rad_s":cmd,"cmd_yaw_rate_rad_s":cmd,
              "left_distance_m":float(np.linalg.norm(new_xyz-score_points["left"])),"right_distance_m":float(np.linalg.norm(new_xyz-score_points["right"])),
              "sensor_raw_normalized_lr":list(map(float,sensors)),"rates_applied_hz_lr":list(map(float,rates)),
              "orn_spikes_left_per_cell":orn_l_counts.astype(int).tolist(),"orn_spikes_right_per_cell":orn_r_counts.astype(int).tolist(),
              "orn_rate_lr_hz":[ol,orate],"pn_type_means":pn_means,"dn_type_means":dn_means,"dn_type_scaled":dn_scaled,
              "pool_LR":pool,"decoder_input":pool.copy(),"neural_input_common_contrast":[common,contrast]})
            xyz,yaw,previous=new_xyz,float(fly.yaw()),new_xyz.copy()
            if step%50==0:
                _atomic(out,payload("running"))
                with log.open("a",encoding="utf-8") as f:f.write(f"progress t={step*DT_S:.2f} frames={len(frames)} xyz={xyz.tolist()} yaw={yaw:.6f} cmd={cmd:.6f}\n")
            ended=getattr(fly,"ended",False); ended=bool(ended() if callable(ended) else ended)
            if ended: status="flight_terminated"; break
        if status=="running":status="duration_reached"
        doc=payload(status); _atomic(out,doc)
        with log.open("a",encoding="utf-8") as f:f.write(f"finished status={status} frames={len(frames)}/201 outcome={doc['result']['outcome']}\n")
        return doc
    finally:
        _close(fly); gc.collect()


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=(307,311,313),required=True)
    parser.add_argument("--condition",choices=CONDITIONS,required=True)
    parser.add_argument("--replicate",type=int,default=1)
    parser.add_argument("--angle-deg",type=int,choices=(30,60),default=DEFAULT_ANGLE_DEG)
    args=parser.parse_args()
    import virtual_gas
    virtual_gas.validate_encoder_equivalence()
    label=f"s{args.seed}-{args.condition}-r{args.replicate}"
    trial_out=OUT/f"angle{args.angle_deg}"
    if (trial_out/f"{label}.json").exists() or (trial_out/f"{label}.log").exists():
        print(f"refusing overwrite existing {label}",file=sys.stderr); return 1
    if args.angle_deg == 60 and args.condition in ("left", "right"):
        sign = 1.0 if args.condition == "left" else -1.0
        expected = (0.660668229022, 0.657813649326) if sign > 0 else (0.657813649326, 0.660668229022)
        source = START + SOURCE_RANGE_M*np.array([0.5, sign*math.sqrt(3)/2, 0.0])
        pair = _sample_pair(START, 0.0, source)
        if not np.allclose(pair, expected, rtol=0, atol=1e-12):
            raise RuntimeError(f"near-field sensor geometry mismatch: {pair}")
    result=run_trial(args.seed,args.condition,args.replicate,args.angle_deg)
    print(json.dumps({"trial_id":label,"status":result["status"],"result":result["result"]},indent=2))
    return 0 if result["status"] in ("duration_reached","flight_terminated") else 1


if __name__=="__main__": raise SystemExit(main())
