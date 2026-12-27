"""Score once. Any later change to the adapter or the data is v2."""
import json, sys
from pathlib import Path
import numpy as np
from metric import evaluate, verdict

HERE = Path(__file__).parent


def main():
    pred_file = HERE / "results" / "predictions.npz"
    out = HERE / "results" / "score.json"
    if out.exists():
        sys.exit(f"{out} exists. Scoring happens once; this would be v2.")
    d = np.load(pred_file, allow_pickle=True)
    s = evaluate(d["deltas"], d["predictions"])

    p = None
    try:
        from scipy.stats import wilcoxon
        finite = np.isfinite(s["margin"])
        if finite.sum() >= 6:
            p = float(wilcoxon(s["margin"][finite]).pvalue)
    except ImportError:
        print("scipy missing: no signed-rank test, verdict cannot reach PASS.")

    v = verdict(s, p)
    report = {
        "n_perturbations": int(s["n_perturbations"]),
        "median_model_pearson_delta": round(s["median_model_r"], 4),
        "median_baseline_pearson_delta": round(s["median_baseline_r"], 4),
        "median_margin": round(s["median_margin"], 4),
        "wilcoxon_p": None if p is None else round(p, 6),
        "verdict": v,
    }
    out.write_text(json.dumps(report, indent=2))
    for k, val in report.items():
        print(f"{k:34} {val}")
    print({
        "FAIL": "\nCellGemma does not generalise to developing neurons. Drop it.",
        "WEAK": "\nNo better than its worst published split. Not a cascade component.",
        "PASS": "\nWorth one more dataset before any further consideration.",
    }[v])


if __name__ == "__main__":
    main()
