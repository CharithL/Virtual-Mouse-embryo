# Protocol, fixed before any run (27 December 2026)

## The question

CellGemma was fine-tuned on cancer lines, CRISPR screens and clinical cohorts.
Its perturbation training contains no neuronal data. Does it predict anything
real in developing human neurons, or does it collapse to the population average
there?

If it collapses, it cannot serve as the upstream expression predictor for the
CHARITH cascade, and that is settled in one number.

## Order

1. Charith approves the run.
2. **Fill the three slots below and commit them.** Dataset accession, decoder,
   gene set. Nothing may change after a score is seen.
3. **Check the adapter** against the model card, as `adapter.py` says at the
   top, and record what was found in the Slots section.
4. **Predict** all perturbations. Commit and push before scoring.
5. **Score once.** `score.py` refuses a second run. Any later change is v2.

## Slots, filled before step 4

| Slot | Value | Filled on |
|---|---|---|
| Dataset accession | *(to fill)* | |
| Decoder used | *(to fill)* | |
| Gene set | top 1,000 expressed in control, fixed per perturbation | |
| `RETURNS_RESIDUAL_ONLY` as found on the card | *(to fill)* | |

Dataset must meet all of: human; developing or immature neurons (iPSC-derived,
fetal progenitor, or organoid); at least 20 perturbations in one system;
control and perturbed transcriptomes; and **not** drawn from CellGemma's
fine-tuning sets, which are Tahoe-100M, SciPlex 3, LINCS L1000, Norman,
Replogle, Virtual Cell Challenge, Parse, Dong, TISCH2, emeraldbay and nadig.

## The comparison

CellGemma predicts the residual from a mean shift. So the mean shift is its own
declared baseline, and beating it is the whole claim. The baseline here is the
leave-one-out average measured response across the other perturbations, so a
perturbation never informs its own baseline.

Metric is Pearson Δ — correlation between predicted and measured differential
expression, per perturbation. Same metric as the preprint, so the number is
directly comparable to its published range.

## Pass marks

Reference points from the preprint: 48.9% of achievable signal averaged over 32
held-out splits; about 0.76 at the best split (Tahoe, unseen perturbations and
cells); 0.16 at the worst (Virtual Cell Challenge), where the population average
itself reaches 0.11 — a margin of 0.05.

| Verdict | Condition | What follows |
|---|---|---|
| FAIL | median margin ≤ 0 | Does not generalise to developing neurons. Drop CellGemma from CHARITH. |
| WEAK | 0 < median margin < 0.05 | No better than its worst published split. Not usable as a cascade component. |
| PASS | median margin ≥ 0.05 and Wilcoxon signed-rank p < 0.05 | Worth one more dataset before any further consideration. |

Report the absolute median Pearson Δ alongside the margin, so the result can be
placed against the 0.16–0.76 range.

## What a PASS would and would not mean

It would mean the model carries signal into a cell type its perturbation
training never saw. It would **not** touch Interface 1. This test is
expression to expression; CHARITH's missing link is expression to *local
protein*, where the only direct developmental measurement gives r = 0.014
between growth-cone mRNA enrichment and protein enrichment. A PASS moves
CellGemma from "irrelevant" to "possible input to Layer 0", and no further.

## Known weaknesses

- **Contamination is likely and only partial.** iPSC-derived and fetal neurons
  are probably inside the 564M pretraining profiles, which come from CZ
  CELLxGENE, the Human Cell Atlas and scBaseCount — the first two covering
  developmental stages. So "unseen cell type" is not clean. "Unseen
  perturbation response" is cleaner, since no neuronal perturbation dataset
  appears in the fine-tuning list. Report the result under the second reading,
  not the first.
- **The adapter is untested.** No machine available when this was written could
  reach huggingface.co or hold the model. Three things must be checked by hand
  before the number means anything; they are listed at the top of `adapter.py`.
  Getting the residual-versus-absolute question wrong inverts the test.
- **Decoder mismatch.** Every shipped decoder was fitted on a non-neuronal
  dataset. Whichever is chosen is itself out of domain, so a FAIL could be the
  decoder rather than the backbone. A FAIL is therefore weaker evidence against
  CellGemma than a PASS is for it.
- **Small n.** Twenty-odd perturbations is thin for a signed-rank test. Report
  the margin distribution, not only the p-value.
- **Not blind.** CellGemma's published numbers were known before these pass
  marks were set. The marks were taken from the paper's own worst split rather
  than chosen freely, which limits but does not remove the problem.
- **One dataset.** A single system cannot separate "fails on neurons" from
  "fails on this dataset".

## Cost

Model download about 8 GB. One GPU is enough — the model is built for a single
workstation card. Expect well under an hour of GPU time for twenty-odd
perturbations. The scorer needs no GPU.
