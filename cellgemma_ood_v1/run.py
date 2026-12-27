"""Predict with CellGemma. Writes predictions; does not score them."""
import argparse, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approved", action="store_true",
                    help="Charith's yes, per PROTOCOL.md step 1")
    ap.add_argument("--data", default=str(HERE / "data" / "perturbations.npz"))
    ap.add_argument("--out", default=str(HERE / "results" / "predictions.npz"))
    a = ap.parse_args()
    if not a.approved:
        sys.exit("Refusing to run without --approved (PROTOCOL.md step 1).")

    d = np.load(a.data, allow_pickle=True)
    deltas, controls = d["deltas"], d["controls"]
    genes = list(d["genes"])
    interventions = list(d["interventions"])
    if deltas.shape[0] < 20:
        sys.exit(f"PROTOCOL needs >=20 perturbations; data has {deltas.shape[0]}.")

    import adapter
    from metric import mean_shift_baseline
    handle = adapter.load()

    preds = np.zeros_like(deltas)
    for i, iv in enumerate(interventions):
        ms = mean_shift_baseline(deltas, i) if adapter.RETURNS_RESIDUAL_ONLY else None
        preds[i] = adapter.predict(handle, controls[i], iv, genes, mean_shift=ms)
        print(f"[{i+1}/{len(interventions)}] {iv}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, predictions=preds, deltas=deltas,
                        genes=np.array(genes, dtype=object),
                        interventions=np.array(interventions, dtype=object))
    print(f"\nWrote {a.out}. Commit and push BEFORE scoring (PROTOCOL.md step 4).")


if __name__ == "__main__":
    main()
