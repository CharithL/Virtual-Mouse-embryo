# CellGemma out-of-domain v1: does it work outside cancer cells?

**Status: designed, not run.** The scorer is tested. The model call is not —
see `adapter.py`.

One question, one number:

> CellGemma's perturbation training is cancer lines, CRISPR screens and
> clinical cohorts, with no neuronal data in it. Fed a perturbation in
> developing human neurons, does it beat the population average, or does it
> have nothing to add there?

```mermaid
flowchart LR
  C[Control neurons: top 1,000 expressed genes] --> M[CellGemma]
  P[Perturbation: CRISPR target or compound] --> M
  M --> D[Predicted differential expression]
  D --> S{Pearson vs measured}
  B[Mean shift: average response across the other perturbations] --> S
  S --> V[Margin: model minus baseline]
```

**Why the mean shift is the comparator.** CellGemma does not predict the
response; it predicts the *residual from the mean shift*. That is its
architecture. If the residual adds nothing, the model is the population
average wearing 4 billion parameters.

**Why this matters for the embryo.** CHARITH needs something to supply the
expression state its cascade starts from. CellGemma is the obvious candidate
and the obvious risk: nothing in its perturbation training resembles a
developing neuron. This test answers that before any of it is built on.

See [PROTOCOL.md](PROTOCOL.md) for the slots to fill, the pass marks and the
known weaknesses. The pass marks are taken from the preprint's own worst
reported split, not chosen freely.

On a fresh GPU box, `vastai_setup.sh` does stage 1: deps, clone, scorer
self-test, model download, and it prints the three answers `adapter.py` needs.
It stops there on purpose.

```sh
bash vastai_setup.sh                  # stage 1, on the GPU box
pip install -r requirements.txt
python -m unittest -v test_metric     # scorer checks; no GPU, no model, no data
# fill the slots in PROTOCOL.md and the three checks in adapter.py first
python run.py --approved              # needs Charith's yes
git add -A && git commit && git push  # before scoring
python score.py                       # once
```

Files: `metric.py` baseline and metric (tested), `adapter.py` the CellGemma
call (**untested**), `run.py` prediction, `score.py` scoring, `test_metric.py`
checks on the scorer, `data/` the dataset, `results/` predictions and score.
