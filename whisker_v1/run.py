"""python run.py calibrate --approved   -> results/params.json (normal mouse only)
   python run.py predict   --approved   -> results/predictions.csv (frozen parameters, never opens altered.json)"""
import argparse, csv, json
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from model import Condition, MODELS, Params, simulate

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CONDITIONS = [Condition(), Condition("nowaves", waves=False),
              Condition("E14", "pad", 14.0), Condition("E14_nowaves", "pad", 14.0, False),
              *[Condition(f"pad_{n}", "pad", d) for n, d in (("E16", 16.), ("E17", 17.), ("E18", 18.), ("P0", 19.))],
              *[Condition(f"rowC_P{i}", "rowC", 19. + i) for i in (0, 1, 2, 3, 4, 6)]]
DRAWS, SEEDS = 200, 10
SENSITIVITY = [{"delta": 1.0}, {"delta": 4.0}, {"residual": 0.0}, {"residual": 0.5}, {"sprout": 0.001}]


def misfit(out, targets):
    return float(sum(((out[k] - t["value"]) / t["tol"]) ** 2 for k, t in targets.items()))


def _fit(job):
    model, p, targets = job
    out = simulate(p, Condition(), model)
    return misfit(out, targets), asdict(p), out


def _run(job):
    tag, model, p, cond, seed = job
    return dict(simulate(p, cond, model, seed), variant=tag)


def calibrate(pool):
    targets = json.loads((HERE / "data/normal.json").read_text())["targets"]
    best = {}
    for model in MODELS:                       # every rival gets the same tuning budget
        rng = np.random.default_rng(20261222)
        draws = [Params(sigma_lip=rng.uniform(.12, .6), rate=np.exp(rng.uniform(np.log(.2), np.log(5))),
                        lam=rng.uniform(.08, .5), sigma_ctx=rng.uniform(.05, .25)) for _ in range(DRAWS)]
        cost, p, out = min(pool.map(_fit, [(model, d, targets) for d in draws]), key=lambda r: r[0])
        best[model] = dict(misfit=cost, params=p, normal=out)
        print(model, round(cost, 2), flush=True)
    (OUT / "params.json").write_text(json.dumps(best, indent=1))


def predict(pool):
    best = json.loads((OUT / "params.json").read_text())
    jobs = []
    for model in MODELS:
        p = Params(**best[model]["params"])
        jobs += [("primary", model, p, c, s) for c in CONDITIONS for s in range(SEEDS)]
        jobs += [(str(v), model, replace(p, **v), c, s) for v in SENSITIVITY for c in CONDITIONS for s in range(2)]
    rows = pool.map(_run, jobs, chunksize=4)
    with open(OUT / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("calibrate", "predict"))
    a.add_argument("--approved", action="store_true", help="only after Charith says yes")
    a = a.parse_args()
    if not a.approved:
        raise SystemExit("Not run: this needs Charith's approval first (see PROTOCOL.md).")
    OUT.mkdir(exist_ok=True)
    with Pool(2) as pool:
        (calibrate if a.stage == "calibrate" else predict)(pool)
