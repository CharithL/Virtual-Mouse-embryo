# Data

`run.py` expects `perturbations.npz` here, with four arrays:

| Key | Shape | Meaning |
|---|---|---|
| `deltas` | (n_perturbations, n_genes) | measured mean(perturbed) − mean(control) |
| `controls` | (n_perturbations, n_genes) | control profile each prediction starts from |
| `genes` | (n_genes,) | gene symbols, the order every row follows |
| `interventions` | (n_perturbations,) | dicts, e.g. `{"kind": "crispr", "target": "MAPT"}` |

Build it with `metric.true_delta` so the measured deltas and the baseline are
computed the same way.

The file is not committed. Record its accession in PROTOCOL.md before the run,
and check it against the exclusion list there — a dataset inside CellGemma's
fine-tuning sets would make the test meaningless.
