"""Two-stage whisker-map growth model (v1). Pure functions; no measured outcomes live here.

Stage 1: brainstem inputs (whisker pad, upper lip) compete for thalamus (VPM).
Stage 2: thalamic axons compete for cortex (S1). Both stages use the same rule.
Axis 0 of a sheet = pad -> lip direction, axis 1 = whisker rows A-E. Time in days, birth = 19.
"""
from dataclasses import dataclass, replace
import numpy as np

ROWS, PAD_ARCS, LIP_ARCS = 5, 6, 8
THAL, PATCH, CTX = (32, 20), (16, 10), (40, 20)
T_THAL, T_CTX, T_END, BIRTH = 16.0, 18.0, 27.0, 19.0
MODELS = ("relay", "cortex_only", "calendar_P0", "calendar_P5")


@dataclass(frozen=True)
class Params:
    # fitted on the normal mouse only
    sigma_lip: float = 0.30   # initial spread of lip axons in thalamus
    rate: float = 1.0         # competition speed, per day
    lam: float = 0.20         # gradient tolerance (smaller = steeper gradient)
    sigma_ctx: float = 0.12   # initial spread of thalamic axons in cortex
    # fixed before any run
    f_thal: float = 0.51      # pad share of normal VPM
    f_ctx: float = 0.43       # pad share of normal barrel cortex
    sigma_pad: float = 0.12
    alpha: float = 1.0        # weight of wave-driven co-activity
    xi: float = 0.10          # distance over which waves correlate neighbours
    delta: float = 2.0        # handicap of an input that lost its whiskers
    residual: float = 0.25    # share of pad axons left after E14 removal
    gamma: float = 0.5        # cost of holding more than a fair share of space
    sprout: float = 0.0       # new branches into untouched ground; off, tested as a variant
    prune: float = 0.01       # a branch thinner than this disappears for good
    dt: float = 0.02


@dataclass(frozen=True)
class Condition:
    name: str = "normal"
    remove: str = "none"      # none | pad | rowC
    day: float = 0.0          # removal day (E14 = 14, P0 = 19)
    waves: bool = True


def sources(p):
    """Target position and labels of every input unit."""
    pos, pad, row = [], [], []
    for is_pad, arcs, lo, hi in ((1, PAD_ARCS, 0, p.f_thal), (0, LIP_ARCS, p.f_thal, 1)):
        for a in range(arcs):
            for r in range(ROWS):
                pos.append((lo + (a + .5) * (hi - lo) / arcs, (r + .5) / ROWS))
                pad.append(is_pad)
                row.append(r)
    return np.array(pos), np.array(pad, bool), np.array(row)


def sites(shape):
    g = np.meshgrid(*[(np.arange(n) + .5) / n for n in shape], indexing="ij")
    return np.stack(g, -1).reshape(-1, 2)


def warp(x, p):
    """Thalamus -> cortex magnification, set by the two normal pad shares only."""
    return np.where(x < p.f_thal, x * p.f_ctx / p.f_thal,
                    p.f_ctx + (x - p.f_thal) * (1 - p.f_ctx) / (1 - p.f_thal))


def dist2(a, b):
    return ((a[:, None] - b[None]) ** 2).sum(-1)


def laplacian(w, shape):
    g = w.reshape(len(w), *shape)
    e = np.pad(g, ((0, 0), (1, 1), (1, 1)), mode="edge")
    out = ((e[:, 2:, 1:-1] + e[:, :-2, 1:-1] - 2 * g) * shape[0] ** 2
           + (e[:, 1:-1, 2:] + e[:, 1:-1, :-2] - 2 * g) * shape[1] ** 2)
    return out.reshape(w.shape)


def compete(w, chemo, corr, handicap, shape, p, t0, t1, waves, lock, snaps=()):
    """Grow density w[input, site]. handicap(t) -> penalty per input.

    lock='overlap': thin branches vanish, so space can be taken only where a rival still has a branch.
    lock=<day>:     no pruning; all change stops on that calendar day.
    """
    kept, fair = {}, w.shape[1] / w.shape[0]
    for k in range(int(round((t1 - t0) / p.dt)) + 1):
        t = t0 + k * p.dt
        for s in snaps:
            if s not in kept and t >= s - 1e-9:
                kept[s] = w.copy()
        if lock != "overlap" and t >= lock:
            continue
        tot = w.sum(0)
        share = w / np.maximum(tot, 1e-9)
        drive = chemo - handicap(t)[:, None] - p.gamma * np.log(np.maximum(w.sum(1), 1e-6) / fair)[:, None]
        if waves:
            drive = drive + p.alpha * (corr @ share)
        w = w + p.dt * (p.rate * w * (drive - (share * drive).sum(0)) + p.rate * w * (1 - tot)
                        + p.sprout * laplacian(w, shape))
        w = np.maximum(w, 0)
        if lock == "overlap":
            w[w < p.prune] = 0
        w /= np.maximum(w.sum(0), 1)
    for s in snaps:
        kept.setdefault(s, w.copy())
    return w, kept


def lost_inputs(cond, pad, row):
    if cond.remove == "pad":
        return pad.copy()
    if cond.remove == "rowC":
        return pad & (row == 2)
    return np.zeros(len(pad), bool)


def simulate(p, cond, model="relay", seed=0, noise=0.05):
    if model not in MODELS:
        raise ValueError(model)
    lock = {"calendar_P0": BIRTH, "calendar_P5": BIRTH + 5}.get(model, "overlap")
    rng = np.random.default_rng(seed)
    pos, pad, row = sources(p)
    lost = lost_inputs(cond, pad, row)
    pen = lambda t, frac: p.delta * frac * (t >= cond.day)

    # stage 1
    xs = sites(THAL)
    d = dist2(pos, xs)
    sig = np.where(pad, p.sigma_pad, p.sigma_lip)[:, None]
    w0 = np.exp(-d / (2 * sig ** 2)) * np.exp(noise * rng.standard_normal(d.shape))
    thal_lost = lost if model != "cortex_only" else np.zeros_like(lost)
    if cond.day < T_THAL:
        w0[thal_lost] *= p.residual
    w0 /= np.maximum(w0.sum(0), 1)
    tw, tsnap = compete(w0, -d / (2 * p.lam ** 2), np.exp(-dist2(pos, pos) / (2 * p.xi ** 2)),
                        lambda t: pen(t, thal_lost.astype(float)), THAL, p, T_THAL, T_END,
                        cond.waves, lock, snaps=(T_THAL, 22.0))
    # stage 2 reads the thalamic labels present on P3 (day 22), when barreloids are visible
    lab = tsnap[22.0].reshape(len(pos), PATCH[0], 2, PATCH[1], 2).mean((2, 4)).reshape(len(pos), -1)
    lab = lab / np.maximum(lab.sum(0), 1e-9)
    pt = sites(PATCH)
    target = np.stack([warp(pt[:, 0], p), pt[:, 1]], 1)
    xc = sites(CTX)
    dc = dist2(target, xc)
    v0 = np.exp(-dc / (2 * p.sigma_ctx ** 2)) * np.exp(noise * rng.standard_normal(dc.shape))
    v0 /= np.maximum(v0.sum(0), 1)
    corr = lab.T @ np.exp(-dist2(pos, pos) / (2 * p.xi ** 2)) @ lab
    frac = lab[lost].sum(0)
    cw, csnap = compete(v0, -dc / (2 * p.lam ** 2), corr, lambda t: pen(t, frac), CTX, p,
                        T_CTX, T_END, cond.waves, lock, snaps=(18.0, 23.0))
    return dict(readout(tsnap, lab, cw, csnap, pad, row), model=model, seed=seed, condition=cond.name)


def overlap(w, pad, thr=0.1):
    tot = w.sum(0)
    cov = tot > .2
    s = w[pad].sum(0) / np.maximum(tot, 1e-9)
    return float(100 * ((s > thr) & (s < 1 - thr) & cov).sum() / max(cov.sum(), 1))


def territory(w, pad):
    tot = w.sum(0)
    s = w[pad].sum(0) / np.maximum(tot, 1e-9)
    cov = tot > .2
    return float((cov & (s >= .5)).mean()), float((cov & (s < .5)).mean())


def readout(tsnap, lab, cw, csnap, pad, row):
    out = {}
    out["thal_overlap_E16"] = overlap(tsnap[T_THAL], pad)
    out["thal_pad"], out["thal_lip"] = territory(tsnap[22.0], pad)
    out["ctx_overlap_E18"] = overlap(lab @ csnap[18.0], pad)
    out["ctx_overlap_P4"] = overlap(lab @ csnap[23.0], pad)
    m = lab @ cw
    out["ctx_pad"], out["ctx_lip"] = territory(m, pad)
    share = m / np.maximum(m.sum(0), 1e-9)
    is_pad = share[pad].sum(0) >= .5
    best = share.max(0)
    out["cluster"] = float(best[is_pad].mean()) if is_pad.any() else float(best.mean())
    rows = np.array([share[pad & (row == r)].sum(0) for r in range(ROWS)]).argmax(0)
    for r, name in enumerate("ABCDE"):
        out["row" + name] = float((is_pad & (rows == r) & (m.sum(0) > .2)).mean())
    return out
