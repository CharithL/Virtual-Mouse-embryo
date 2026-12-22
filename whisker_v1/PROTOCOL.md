# Protocol, fixed before any run (22 December 2026)

## Order
1. Charith approves the run.
2. **Calibrate** four numbers per model (lip spread, competition speed, gradient tolerance, cortical spread) on `data/normal.json` only. 200 random draws per model.
3. **Gate.** If `relay` misses any normal target by more than twice its tolerance, stop and report. Do not score.
4. **Predict** all conditions with frozen parameters, 10 seeds. Commit and push before scoring.
5. **Score once.** Any later change to the model is v2.

## Tests

| Test | Mouse result | Pass mark |
|---|---|---|
| T1 Main whiskers removed at E14 | Lip area +34% | Lip area +17% to +51% |
| T2 Removed at birth | No significant area change | Both areas within 10% of normal |
| T3 E14 removal, waves blocked | Same shift, no barrels | Lip change within 10 points of T1 and at least +10%; barrel sharpness at most half of normal |
| T4 Waves blocked only | Areas nearly unchanged, no barrels | Both areas within 10%; barrel sharpness at most half |
| T5 Row C removed on P0, P1, P2, P3, P4, P6 | Row C at 17, 16, 38, 52, 79, 100% of normal | Average (RMS) error at most 15 points |

T1-T4: Anibal-Martinez 2025 (10.1038/s41467-025-57052-w). T5: Woolsey & Wann 1976 (10.1002/cne.901700105); the paper's day 1 is P0.

**Our idea is supported** only if `relay` passes T1, T2 and T5 and no rival passes all three. If a rival also passes, the test cannot tell them apart. If `relay` fails any of the three, the idea fails in this form.

Reported without a pass mark: thalamus areas after E14 removal (0.2x pad, 2.3x lip), pad area in cortex after E14 removal (0.46x), and removal at E16, E17 and E18, for which we have no data. Sensitivity runs change one fixed setting at a time and cannot rescue a failed primary result.

## Known weaknesses
- **Not blind.** We knew every result above before designing the model. The overlap idea itself came from the T1-T4 paper. T5 comes from an independent study, so it carries the most weight.
- **T2 is a real risk for our idea.** Cortical responses to pad and lip still overlap by about 30% at E18. If the axons overlap as much at birth, the rule predicts a shift that real mice do not show.
- **Rough inputs.** Overlap values were read off bar charts. Normal area shares were traced by hand on one example picture each. The paper's Source Data file would replace both.
- **Stand-in measure.** Overlap in the cortex was measured from activity, not axons.
- **Set by judgement, not data:** the handicap of an input that lost its whiskers (2), the share of pad axons left after E14 removal (0.25), and the strengths of waves and of the space cost. The first two are varied in the sensitivity runs.
- **Simplified anatomy.** Flat sheets, 30 pad and 40 lip inputs. The brainstem is not modelled separately. Gradient steepness is tuned, not measured.
- **Not covered:** loss of ephrin-A5, scrambled axon order, and anything human.

## Cost
About one hour on two processor cores. No GPU, no paid computing.
