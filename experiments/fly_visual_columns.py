"""Map recorded R1-6 cells to optic-lobe columns and sample local RGB patches.

Column assignments are inferred from summed absolute model weights onto
same-hemisphere, anatomically assigned L1/L2/L3 cells.  The camera projection
is an explicit approximation: Zhao p/q coordinates become posterior h=q-p
and dorsal v=p+q; right-eye posterior points right, left is mirrored.  This
uses bilateral metric eye frames but does not claim calibrated photoreceptor
optics or biological color processing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports" / "Drosophila_brain_model-main"
ASSIGNMENTS = ROOT / "reports" / "fly-vision" / "column_assignment.csv.gz"
TYPES = ROOT / "reports" / "codex783-types.csv.gz"
SIDES = ROOT / "reports" / "codex783-sides.csv.gz"
CONNECTIVITY = DATA / "Connectivity_783.parquet"
CACHE = ROOT / "reports" / "fly-vision" / "retina-column-map-v2.json"
FORMAT_VERSION = 2
MIN_EVIDENCE = 1.0  # absolute summed model-weight units; at least one unit of support
RGB_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=float)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_hashes() -> dict[str, str]:
    comp = DATA / "Completeness_783.csv"
    return {str(path.relative_to(ROOT)): sha256(path)
            for path in (comp, TYPES, SIDES, ASSIGNMENTS, CONNECTIVITY)}


def _cell_columns() -> pd.DataFrame:
    root_ids = pd.read_csv(DATA / "Completeness_783.csv", index_col=0).index.astype(str)
    types = pd.read_csv(TYPES, dtype=str).set_index("root_id")["primary_type"].reindex(root_ids).fillna("")
    sides = pd.read_csv(SIDES, dtype=str).set_index("root_id")["side"].reindex(root_ids).fillna("")
    out = pd.DataFrame({"root_id": root_ids, "type": types.to_numpy(), "side": sides.to_numpy()})
    out["index"] = np.arange(len(out), dtype=np.int32)
    return out


def _unique_column_geometry(assignments: pd.DataFrame) -> dict[str, dict[str, float]]:
    geometry = {}
    for (side, col_id), rows in assignments.groupby(["hemisphere", "column_id"], sort=False):
        coords = rows[["p", "q"]].drop_duplicates()
        if len(coords) != 1:
            raise ValueError(f"column {side}:{col_id} has inconsistent p/q coordinates")
        geometry[f"{side}:{col_id}"] = {"p": float(coords.iloc[0].p), "q": float(coords.iloc[0].q)}
    return geometry


def build_mapping(cache_path: Path = CACHE, force: bool = False) -> dict:
    """Build or load a hash-validated mapping without constructing a Brian brain."""
    hashes = input_hashes()
    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("format_version") == FORMAT_VERSION and cached.get("input_sha256") == hashes:
            cached["cache_path"] = str(cache_path)
            return cached

    cells = _cell_columns()
    assignments = pd.read_csv(ASSIGNMENTS, dtype={"root_id": str, "hemisphere": str, "type": str})
    assignments["root_id"] = assignments["root_id"].astype(str)
    assignments["column_id"] = assignments["column_id"].astype(str)
    for field in ("p", "q"):
        assignments[field] = pd.to_numeric(assignments[field], errors="coerce")
    if assignments[["p", "q"]].isna().any().any():
        raise ValueError("column assignment table contains missing p/q coordinates")
    geometry = _unique_column_geometry(assignments)
    target = assignments[assignments["type"].isin(("L1", "L2", "L3"))]
    target = target[["root_id", "hemisphere", "type", "column_id"]].drop_duplicates("root_id")
    target = target.merge(cells[["root_id", "index", "type", "side"]], on="root_id", how="inner", suffixes=("_assigned", "_codex"))
    target = target[(target["type_assigned"] == target["type_codex"]) &
                    (target["hemisphere"] == target["side"])].copy()
    target["column_key"] = target["hemisphere"].astype(str) + ":" + target["column_id"].astype(str)
    target_idx = target["index"].to_numpy(dtype=np.int32)
    column_by_index = np.full(len(cells), "", dtype=object)
    column_by_index[target_idx] = target["column_key"].to_numpy(dtype=object)
    side_by_index = cells["side"].to_numpy(dtype=object)
    type_by_index = cells["type"].to_numpy(dtype=object)
    r1 = cells[cells["type"] == "R1-6"]
    r_indices = r1["index"].to_numpy(dtype=np.int32)
    r_sides = r1["side"].to_numpy(dtype=object)

    conn = pd.read_parquet(CONNECTIVITY, columns=[
        "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    pre = conn["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = conn["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    weight = conn["Excitatory x Connectivity"].to_numpy(dtype=np.float64)
    mask = np.isin(pre, r_indices) & (column_by_index[post] != "")
    mask &= side_by_index[pre] == side_by_index[post]
    pre, post, weight = pre[mask], post[mask], np.abs(weight[mask])
    edges = pd.DataFrame({"pre": pre, "column_id": column_by_index[post], "evidence": weight})
    scores = edges.groupby(["pre", "column_id"], sort=False, as_index=False)["evidence"].sum()
    score_groups = {int(i): g.sort_values("column_id") for i, g in scores.groupby("pre", sort=False)}
    mapped = 0
    tied = 0
    unmapped = 0
    cell_records = []
    for idx, root_id, side in zip(r_indices, r1["root_id"].tolist(), r_sides.tolist()):
        table = score_groups.get(int(idx))
        status, chosen, evidence, tied_ids = "unmapped", None, 0.0, []
        if table is not None and not table.empty:
            max_evidence = float(table["evidence"].max())
            winners = table[np.isclose(table["evidence"], max_evidence, rtol=1e-12, atol=1e-12)]
            tied_ids = winners["column_id"].astype(str).tolist()
            evidence = max_evidence
            if evidence >= MIN_EVIDENCE and len(tied_ids) == 1:
                status, chosen = "mapped", tied_ids[0]
            elif evidence >= MIN_EVIDENCE and len(tied_ids) > 1:
                status = "tie"
        if status == "mapped":
            mapped += 1
        elif status == "tie":
            tied += 1
        else:
            unmapped += 1
        coord = geometry.get(chosen, {})
        cell_records.append({"root_id": str(root_id), "index": int(idx), "side": str(side),
                             "column_key": chosen,
                             "column_id": chosen.split(":", 1)[1] if chosen else None, "status": status,
                             "evidence_abs_weight": evidence, "candidate_columns": tied_ids,
                             "p": coord.get("p"), "q": coord.get("q")})
    counts = {side: {key: sum(c["side"] == side and c["status"] == key for c in cell_records)
                     for key in ("mapped", "tie", "unmapped")} for side in ("left", "right")}
    cache = {"format_version": FORMAT_VERSION, "input_sha256": hashes,
             "cache_path": str(cache_path),
             "algorithm": {"postsynaptic_types": ["L1", "L2", "L3"],
                           "weight": "sum(abs(Excitatory x Connectivity)) per R1-6 -> column",
                           "same_side_only": True, "minimum_evidence": MIN_EVIDENCE,
                           "tie_policy": "unmapped to pooled mean",
                           "orientation": "right posterior screen-right; left horizontally mirrored",
                           "camera_projection": "u=(q-p)*sqrt(3)/2, v=(p+q)/2; equal pixel scale; mapped R1-6 column bounds normalized to image aperture with 2 px margin; dorsal is up"},
             "counts": {"total": len(cell_records), "by_side": counts,
                        "mapped": mapped, "ties": tied, "unmapped": unmapped},
             "column_geometry": geometry, "cells": cell_records}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")
    return cache


def project_columns(geometry: dict, side: str, width: int, height: int, margin: int = 4):
    """Map the hex lattice into a normalized camera aperture with equal scale."""
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    if any(":" in str(key) for key in geometry):
        geometry = {key: value for key, value in geometry.items() if str(key).startswith(f"{side}:")}
    sign = 1.0 if side == "right" else -1.0
    coords = {}
    for column_id, pq in geometry.items():
        p, q = float(pq["p"]), float(pq["q"])
        # +p/+q are 120 degrees apart: posterior h=(q-p)*sqrt(3)/2,
        # dorsal v=(p+q)/2. Right posterior projects right; left is mirrored.
        coords[str(column_id)] = (sign * (q - p) * np.sqrt(3.0) / 2.0, (p + q) / 2.0)
    xy = np.asarray(list(coords.values()), dtype=float)
    if xy.size == 0:
        return {}
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = np.maximum(hi - lo, 1.0)
    scale = min((width - 2 * margin) / span[0], (height - 2 * margin) / span[1])
    center = (lo + hi) / 2.0
    frame_center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    return {column_id: (float(frame_center[0] + scale * (u - center[0])),
                        float(frame_center[1] - scale * (v - center[1])))
            for column_id, (u, v) in coords.items()}


def _rgb_luminance(image) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] not in (3, 4) or not a.shape[0] or not a.shape[1]:
        raise ValueError("expected a non-empty HxWx3 RGB or HxWx4 RGBA image")
    rgb = a[..., :3].astype(float)
    if np.issubdtype(a.dtype, np.integer):
        rgb /= float(np.iinfo(a.dtype).max)
    elif not np.all(np.isfinite(rgb)) or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("float RGB pixels must be finite and within [0,1]")
    return rgb @ RGB_LUMA


def voronoi_partition(centers: dict[str, tuple[float, float]], width: int, height: int):
    """Return fixed nearest-column labels for every pixel, including margins."""
    keys = list(centers)
    xy = np.asarray([centers[key] for key in keys], dtype=float)
    if not keys:
        return keys, np.zeros((height, width), dtype=np.int32)
    yy, xx = np.indices((height, width))
    pixels = np.column_stack((xx.ravel(), yy.ravel()))
    labels = np.empty(len(pixels), dtype=np.int32)
    # Chunked exact nearest-centre assignment keeps peak memory small and
    # covers camera margins as well as the centers of the optical columns.
    for start in range(0, len(pixels), 512):
        chunk = pixels[start:start + 512]
        delta = chunk[:, None, :] - xy[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", delta, delta)
        labels[start:start + len(chunk)] = np.argmin(dist2, axis=1)
    return keys, labels.reshape(height, width)


def sample_voronoi_fields(image, partition):
    """Average Rec.709 luminance over each column's full Voronoi pixel field."""
    lum = _rgb_luminance(image)
    keys, labels = partition
    labels = np.asarray(labels, dtype=np.int32)
    if labels.shape != lum.shape:
        raise ValueError("partition shape must match the RGB image dimensions")
    labels = labels.ravel()
    sums = np.bincount(labels, weights=lum.ravel(), minlength=len(keys))
    counts = np.bincount(labels, minlength=len(keys))
    means = sums / np.maximum(counts, 1)
    return {key: float(means[i]) for i, key in enumerate(keys)}


class VisualColumnEncoder:
    """Convert binocular frames to per-R1-6 luminance and diagnostics."""

    def __init__(self, root_ids, sides, cache=None):
        self.cache = cache or build_mapping()
        self.cache_path = Path(self.cache.get("cache_path", CACHE))
        self.map_sha256 = sha256(self.cache_path) if self.cache_path.exists() else None
        records = {item["root_id"]: item for item in self.cache["cells"]}
        self.root_ids = [str(x) for x in root_ids]
        self.sides = np.asarray(sides, dtype=object)
        self.records = [records.get(rid, {"status": "unmapped", "column_id": None, "side": str(side)})
                        for rid, side in zip(self.root_ids, self.sides)]
        self.geometry = self.cache["column_geometry"]
        self._partition_cache = {}

    def _centers(self, side, width, height):
        column_keys = sorted({r.get("column_key") for r, s in zip(self.records, self.sides)
                              if s == side and r.get("status") == "mapped" and r.get("column_key")})
        geometry = {key: self.geometry[key] for key in column_keys}
        centers = project_columns(geometry, side, width, height, margin=2)
        return centers

    def encode(self, left_image, right_image, mode="vision"):
        sides_images = {"left": left_image, "right": right_image}
        whole = {side: float(np.mean(_rgb_luminance(image))) for side, image in sides_images.items()}
        grand = (whole["left"] + whole["right"]) / 2.0
        if mode not in ("vision", "uniform"):
            raise ValueError("mode must be vision or uniform")
        values = np.empty(len(self.records), dtype=float)
        diagnostics = {side: {"mapped_count": 0, "tie_count": 0, "unmapped_count": 0,
                              "fallback_count": 0, "pooled_luminance": whole[side]}
                       for side in ("left", "right")}
        for side in ("left", "right"):
            indices = [i for i, r in enumerate(self.records) if self.sides[i] == side]
            if mode == "uniform":
                values[indices] = grand
                for i in indices:
                    status = self.records[i].get("status", "unmapped")
                    diagnostics[side][f"{status}_count"] += 1
                diagnostics[side]["fallback_count"] = len(indices)
                continue
            image = sides_images[side]
            height, width = np.asarray(image).shape[:2]
            cache_key = (side, width, height)
            if cache_key not in self._partition_cache:
                centers = self._centers(side, width, height)
                self._partition_cache[cache_key] = voronoi_partition(centers, width, height)
            patch_values = sample_voronoi_fields(image, self._partition_cache[cache_key])
            for i in indices:
                record = self.records[i]
                status = record.get("status", "unmapped")
                diagnostics[side][f"{status}_count"] += 1
                column_key = record.get("column_key")
                if status == "mapped" and column_key in patch_values:
                    values[i] = patch_values[column_key]
                else:
                    values[i] = whole[side]
                    diagnostics[side]["fallback_count"] += 1
        by_side = {side: values[self.sides == side] for side in ("left", "right")}
        diagnostics["whole_frame_luminance"] = whole
        diagnostics["applied_whole_frame_luminance"] = {side: grand if mode == "uniform" else whole[side]
                                                         for side in ("left", "right")}
        diagnostics["cell_luminance_mean"] = {side: float(np.mean(by_side[side])) if by_side[side].size else 0.0
                                              for side in ("left", "right")}
        diagnostics["mode"] = mode
        return values, diagnostics


def audit_daylit(image_dir: Path = ROOT / "reports" / "fly-vision" / "eye-check-daylit",
                 out_path: Path = ROOT / "reports" / "fly-vision" / "retina-spatial-preflight-v2.json") -> dict:
    """Compare actual none/left/right/both frames at mapped cells, no Brain run."""
    from PIL import Image

    cache = build_mapping()
    records = cache["cells"]
    encoder = VisualColumnEncoder([r["root_id"] for r in records], [r["side"] for r in records], cache=cache)
    files = [image_dir / f"{scene}_{side}.png" for scene in ("none", "left", "right", "both")
             for side in ("left", "right")]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing daylit eye images: " + ", ".join(missing))

    def load(scene):
        return {side: np.asarray(Image.open(image_dir / f"{scene}_{side}.png").convert("RGB"))
                for side in ("left", "right")}

    baseline_images = load("none")
    baseline, _ = encoder.encode(baseline_images["left"], baseline_images["right"], mode="vision")
    mapped_mask = np.array([r.get("status") == "mapped" for r in encoder.records], dtype=bool)
    report = {"format_version": 2, "image_dir": str(image_dir),
              "column_map_path": str(encoder.cache_path), "column_map_sha256": encoder.map_sha256,
              "v783_input_sha256": cache["input_sha256"],
              "baseline_scene": "none", "mode": "vision",
              "camera_projection": cache["algorithm"]["camera_projection"],
              "pixel_to_column": "nearest mapped R1-6 column, Voronoi mean over every pixel including margins",
              "images_sha256": {p.name: sha256(p) for p in files}, "scenes": {}}
    for scene in ("left", "right", "both"):
        images = load(scene)
        values, diagnostics = encoder.encode(images["left"], images["right"], mode="vision")
        changed = np.abs(values - baseline) > 1e-12
        scene_result = {"whole_frame_luminance": diagnostics["whole_frame_luminance"],
                        "sides": {}}
        for side in ("left", "right"):
            side_mask = encoder.sides == side
            mapped_changed = side_mask & mapped_mask & changed
            fallback_changed = side_mask & ~mapped_mask & changed
            columns = sorted({encoder.records[i]["column_key"] for i in np.flatnonzero(mapped_changed)})
            scene_result["sides"][side] = {
                "mapped_cells_with_changed_local_input": int(np.count_nonzero(mapped_changed)),
                "unique_columns_with_changed_local_input": len(columns),
                "changed_column_keys": columns,
                "fallback_cells_changed_by_pooled_input": int(np.count_nonzero(fallback_changed)),
                "mapped_cells_total": int(np.count_nonzero(side_mask & mapped_mask)),
                "cell_luminance_mean": float(np.mean(values[side_mask])) if np.any(side_mask) else 0.0,
                "cell_luminance_mean_delta_vs_none": float(np.mean(values[side_mask] - baseline[side_mask])) if np.any(side_mask) else 0.0,
            }
        scene_result["cell_luminance_sha256"] = hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()
        scene_result["scene_vs_none_pixel_luminance_delta"] = {
            side: float(np.mean(np.abs(_rgb_luminance(images[side]) - _rgb_luminance(baseline_images[side]))))
            for side in ("left", "right")}
        report["scenes"][scene] = scene_result

    required_changes = (("left", "left"), ("right", "right"), ("both", "left"), ("both", "right"))
    for scene, side in required_changes:
        count = report["scenes"][scene]["sides"][side]["mapped_cells_with_changed_local_input"]
        if count <= 0:
            raise AssertionError(f"daylit {scene} scene changed no mapped {side} R1-6 local inputs")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def synthetic_translation_selftest() -> dict:
    """Check equal-mean translated spots activate different nearby columns."""
    a_id, b_id = "right:a", "right:b"
    geometry = {a_id: {"p": -4, "q": 4}, b_id: {"p": 4, "q": -4}}
    pts = project_columns(geometry, "right", 160, 120, margin=6)
    radius = 2
    a, b = np.zeros((120, 160, 3), dtype=np.uint8), np.zeros((120, 160, 3), dtype=np.uint8)
    for image, column in ((a, a_id), (b, b_id)):
        x, y = map(lambda z: int(round(z)), pts[column])
        image[y-radius:y+radius+1, x-radius:x+radius+1] = 255
    if not np.isclose(np.mean(_rgb_luminance(a)), np.mean(_rgb_luminance(b)), atol=0.0):
        raise AssertionError("translated spots changed global mean luminance")
    fake_cache = {"cells": [
        {"root_id": "cell-a", "side": "right", "status": "mapped", "column_key": a_id},
        {"root_id": "cell-b", "side": "right", "status": "mapped", "column_key": b_id}],
        "column_geometry": geometry}
    encoder = VisualColumnEncoder(["cell-a", "cell-b"], ["right", "right"], cache=fake_cache)
    luminance_a, _ = encoder.encode(np.zeros_like(a), a, mode="vision")
    luminance_b, _ = encoder.encode(np.zeros_like(b), b, mode="vision")
    if int(np.argmax(luminance_a)) != 0 or int(np.argmax(luminance_b)) != 1:
        raise AssertionError("translated spot did not move activity between mapped columns")
    return {"global_mean_luminance": float(np.mean(_rgb_luminance(a))),
            "spot_a_active_column": a_id, "spot_b_active_column": b_id,
            "active_column_changed": a_id != b_id, "passed": True}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-map", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--audit-daylit", action="store_true")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "reports" / "fly-vision" / "eye-check-daylit")
    parser.add_argument("--audit-out", type=Path, default=ROOT / "reports" / "fly-vision" / "retina-spatial-preflight-v2.json")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(synthetic_translation_selftest(), indent=2))
    if args.build_map:
        cache = build_mapping(force=args.force)
        print(json.dumps({"cache": str(CACHE), "counts": cache["counts"],
                          "input_sha256": cache["input_sha256"]}, indent=2))
    if args.audit_daylit:
        print(json.dumps(audit_daylit(args.image_dir, args.audit_out), indent=2))
