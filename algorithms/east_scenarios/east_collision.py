"""Dense-time oriented-box checks for synthetic background traffic.

Checks use interpolated script positions/headings, not renderer pixels. They
do not certify closed-loop safety, traffic-law compliance, or reactive behavior.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

BACKGROUND_CLEARANCE_M = .3
CHECK_SUBSTEPS = 5  # 0.1 s scripts -> 0.02 s inspection grid
FILTER_VERSION = "background-obb-clearance-v1"


def prepare_actor(actor, substeps=CHECK_SUBSTEPS):
    if not isinstance(substeps, int) or isinstance(substeps, bool) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    positions = np.asarray(actor["positions"], dtype=float)
    headings = np.asarray(actor["headings"], dtype=float)
    valid = np.asarray(actor["valid"], dtype=bool)
    size = len(valid)
    if positions.shape != (size, 2) or headings.shape != (size,) or size < 2:
        raise ValueError("Invalid actor arrays")
    if not np.isfinite(positions).all() or not np.isfinite(headings).all():
        raise ValueError("Non-finite actor arrays")
    length, width = float(actor["length"]), float(actor["width"])
    if not math.isfinite(length+width) or min(length, width) <= 0:
        raise ValueError("Invalid actor dimensions")
    query = np.arange((size-1)*substeps+1, dtype=float)/substeps
    original = np.arange(size, dtype=float)
    p = np.column_stack([np.interp(query, original, positions[:, i]) for i in (0, 1)])
    h = np.interp(query, original, np.unwrap(headings))
    # An actor remains present until its next invalid script frame. It is never
    # made visible BEFORE its actual birth. The final valid interval is checked.
    v = valid[np.floor(query+1e-9).astype(int)]
    return dict(id=actor["id"], type=actor["type"], is_ego=bool(actor["is_ego"]),
                position=p, cosine=np.cos(h), sine=np.sin(h), valid=v,
                length=length, width=width, substeps=substeps)


def first_overlap(a, b, clearance_m=BACKGROUND_CLEARANCE_M):
    """Return first dense-grid overlap index; expand each box by margin/2.

    A 0.3 m clearance expands EACH half-length/half-width by 0.15 m. Touching
    exact unexpanded boxes (clearance=0) do not count as positive-area overlap.
    """
    if not math.isfinite(clearance_m) or clearance_m < 0:
        raise ValueError("clearance must be finite and nonnegative")
    if a["valid"].shape != b["valid"].shape or a["substeps"] != b["substeps"]:
        raise ValueError("Actor time grids differ")
    active = a["valid"] & b["valid"]
    if not active.any():
        return None
    al, aw = a["length"]/2+clearance_m/2, a["width"]/2+clearance_m/2
    bl, bw = b["length"]/2+clearance_m/2, b["width"]/2+clearance_m/2
    delta = b["position"]-a["position"]
    radius = math.hypot(al, aw)+math.hypot(bl, bw)
    near = active & (np.sum(delta*delta, axis=1) <= radius*radius)
    indices = np.flatnonzero(near)
    if not len(indices):
        return None
    d = delta[indices]
    ac, ass = a["cosine"][indices], a["sine"][indices]
    bc, bs = b["cosine"][indices], b["sine"][indices]
    cosine, sine = np.abs(ac*bc+ass*bs), np.abs(ac*bs-ass*bc)
    overlap = ((np.abs(d[:, 0]*ac+d[:, 1]*ass) < al+bl*cosine+bw*sine-1e-9)
               & (np.abs(-d[:, 0]*ass+d[:, 1]*ac) < aw+bl*sine+bw*cosine-1e-9)
               & (np.abs(d[:, 0]*bc+d[:, 1]*bs) < bl+al*cosine+aw*sine-1e-9)
               & (np.abs(-d[:, 0]*bs+d[:, 1]*bc) < bw+al*sine+aw*cosine-1e-9))
    hits = indices[overlap]
    return int(hits[0]) if len(hits) else None


def background_conflicts(actors, clearance_m=BACKGROUND_CLEARANCE_M, substeps=CHECK_SUBSTEPS):
    prepared = [prepare_actor(a, substeps) for a in actors if not a["is_ego"]]
    conflicts = []
    for a, b in itertools.combinations(prepared, 2):
        hit = first_overlap(a, b, clearance_m)
        if hit is not None:
            conflicts.append(dict(actors=[a["id"], b["id"]], types=sorted([a["type"], b["type"]]),
                                  time_s=round(hit*.1/substeps, 4), dense_index=hit))
    return conflicts
