# Whisker map v1: where is the whisker-lip border fixed?

**Status: designed, not run.** No calibration, prediction or score exists yet.

A small growth model of the mouse whisker pathway. It asks one question:

> If the main whiskers are destroyed at E14, the lip area takes over their space. If they are destroyed at birth, it does not. Can one simple growth rule, tuned only on a normal mouse, reproduce both?

```mermaid
flowchart LR
  F[Whisker pad and lip inputs] -->|from E16| T[Thalamus: inputs overlap, compete, separate]
  T -->|labels on P3| C[Cortex: thalamic axons compete, from E18]
  G[Chemical gradients] --> T
  G --> C
  W[Early activity waves] --> T
  W --> C
```

**The rule.** An axon can take over space only where it already has a branch. Weak branches vanish. So once two inputs have separated, their border stays put. Nothing in the code says "stop at birth".

**The rivals**, each tuned with the same effort:

| Model | Idea |
|---|---|
| `relay` | The overlap rule works in the thalamus and the cortex follows (our idea) |
| `cortex_only` | Same rule, but the thalamus never changes |
| `calendar_P0` | No overlap rule; everything freezes at birth |
| `calendar_P5` | No overlap rule; everything freezes at P5 |

See [PROTOCOL.md](PROTOCOL.md) for the tests and pass marks.

```sh
pip install -r requirements.txt
python -m unittest -v test_model      # toy checks only
python run.py calibrate --approved    # needs Charith's yes
python run.py predict --approved
python score.py                       # once
```

Files: `model.py` the model, `run.py` calibration and prediction, `score.py` scoring, `data/normal.json` what tuning may see, `data/altered.json` what only the scorer may see.
