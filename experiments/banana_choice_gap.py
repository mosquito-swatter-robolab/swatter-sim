import numpy as np


def signed_surface_gap(p, pts, banana_radius=0.0085, sphere_radius=0.0015):
    p = np.asarray(p, dtype=float)
    pts = np.asarray(pts, dtype=float)
    if pts.ndim == 1:
        pts = pts[None, :]
    if pts.shape[0] == 0:
        return np.inf
    if pts.shape[0] == 1:
        d = np.linalg.norm(p - pts[0])
    else:
        a = pts[:-1]
        ab = pts[1:] - a
        ap = p - a
        denom = np.einsum("ij,ij->i", ab, ab)
        safe = np.where(denom > 0.0, denom, 1.0)
        t = np.where(denom > 0.0, np.einsum("ij,ij->i", ap, ab) / safe, 0.0)
        t = np.clip(t, 0.0, 1.0)
        closest = a + t[:, None] * ab
        d = np.linalg.norm(p - closest, axis=1).min()
    return float(d - banana_radius - sphere_radius)
