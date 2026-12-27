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

**Revised 27 December 2026, before any run**, from the model card's own
benchmark table, which the setup script pulled off the shipped README. The
first version of this file set the bar at a margin of 0.05, taken from a news
report of the Virtual Cell Challenge split. The card's real table is far more
demanding, so the bar goes up.

| Dataset | Split | CellGemma | Mean shift | Margin |
|---|---|---|---|---|
| Tahoe | Unseen pert./cell | 0.76 | 0.56 | 0.20 |
| Tahoe | Unseen perturbation | 0.56 | 0.26 | 0.30 |
| Tahoe | Unseen mechanism | 0.56 | 0.30 | 0.26 |
| Tahoe | Unseen cell line | 0.73 | 0.59 | 0.14 |
| EmeraldBay | Unseen pert./cell | 0.48 | 0.30 | 0.18 |
| EmeraldBay | Unseen perturbation | 0.25 | 0.05 | 0.20 |
| EmeraldBay | Unseen mechanism | 0.34 | 0.08 | 0.26 |
| EmeraldBay | Unseen cell line | 0.43 | 0.25 | 0.18 |
| SciPlex | Unseen pert./cell | 0.23 | 0.09 | 0.14 |
| SciPlex | Unseen perturbation | 0.28 | 0.10 | 0.18 |

Every margin CellGemma reports is between 0.14 and 0.30. The smallest is 0.14,
so that is the bar: anything less is below the worst result the model claims
for itself.

| Verdict | Condition | What follows |
|---|---|---|
| FAIL | median margin at or below 0 | Does not generalise to developing neurons. Drop CellGemma from CHARITH. |
| WEAK | 0 < median margin < 0.14 | Below its own worst published split. Not usable as a cascade component. |
| PASS | median margin at or above 0.14 and Wilcoxon signed-rank p < 0.05 | Worth one more dataset before any further consideration. |

Note the absolute scores vary hugely by dataset: 0.76 on Tahoe, 0.23 on
SciPlex. So the margin, not the absolute Pearson, is what carries the verdict.
Report both.

### Two baselines, both reported

Each shipped decoder carries its own fixed `mean_delta_global.json` -- a
dataset-wide mean shift fitted on cancer or immune data. There is no neuron
decoder, so that baseline would be out of domain here, and beating it would be
a hollow win against something no one studying neurons would use.

So the prompt is given, and the margin computed against, a mean shift derived
leave-one-out from the neuron dataset itself. That is the strongest simple
alternative a researcher with this data actually has, and it is the comparison
that decides whether CellGemma earns its place.

The decoder's shipped mean shift is reported alongside, as a second number, so
the gap between the two is visible.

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
