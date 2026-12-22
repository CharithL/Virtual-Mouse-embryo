"""Score frozen predictions once. The only program that opens data/altered.json."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DAYS = ("P0", "P1", "P2", "P3", "P4", "P6")


def table(rows, model, variant="primary"):
    acc = defaultdict(list)
    for r in rows:
        if r["model"] == model and r["variant"] == variant:
            for k in ("ctx_pad", "ctx_lip", "thal_pad", "thal_lip", "cluster", "rowC"):
                acc[r["condition"], k].append(float(r[k]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def score(t, obs):
    rel = lambda c, k: t[c, k] / t["normal", k] if t["normal", k] > 0 else float("nan")
    lip, want = rel("E14", "ctx_lip"), obs["anibal_martinez_2025"]["E14"]["ctx_lip"]
    curve = np.array([100 * rel("rowC_" + d, "rowC") for d in DAYS])
    seen = np.array([obs["woolsey_wann_1976"]["rowC_percent"][d] for d in DAYS], float)
    rmse = float(np.sqrt(np.mean((curve - seen) ** 2)))
    still = lambda c: all(abs(rel(c, k) - 1) <= .10 for k in ("ctx_pad", "ctx_lip"))
    flat = lambda c: rel(c, "cluster") <= .5
    return {
        "T1_E14_lip_grows": (1 + .5 * (want - 1) <= lip <= 1 + 1.5 * (want - 1), round(lip, 3)),
        "T2_P0_border_holds": (still("pad_P0"), [round(rel("pad_P0", k), 3) for k in ("ctx_pad", "ctx_lip")]),
        "T3_E14_nowaves": (abs(rel("E14_nowaves", "ctx_lip") - lip) <= .10 and lip >= 1.10 and flat("E14_nowaves"),
                           [round(rel("E14_nowaves", "ctx_lip"), 3), round(rel("E14_nowaves", "cluster"), 3)]),
        "T4_nowaves_only": (still("nowaves") and flat("nowaves"), round(rel("nowaves", "cluster"), 3)),
        "T5_rowC_curve": (rmse <= 15, dict(rmse=round(rmse, 1), curve=curve.round(1).tolist())),
        "report_thalamus_E14": (None, [round(rel("E14", k), 3) for k in ("thal_pad", "thal_lip")]),
        "report_pad_E14": (None, round(rel("E14", "ctx_pad"), 3)),
    }


if __name__ == "__main__":
    rows = list(csv.DictReader(open(HERE / "results/predictions.csv")))
    obs = json.loads((HERE / "data/altered.json").read_text())
    res = {v: {m: score(table(rows, m, v), obs) for m in sorted({r["model"] for r in rows})}
           for v in sorted({r["variant"] for r in rows})}
    (HERE / "results/scores.json").write_text(json.dumps(res, indent=1, default=lambda x: x.item()))
    json.dump(res["primary"], sys.stdout, indent=1, default=lambda x: x.item())
