#!/usr/bin/env bash
# Paste-and-run on a fresh vast.ai GPU box.
# Stage 1: set up, fetch CellGemma, and print what is needed to finish adapter.py.
# It does NOT run the test - adapter.py is deliberately unimplemented until the
# three checks below are answered from the model's own files.

set -u
echo "=== GPU ==="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no nvidia-smi"
echo "=== disk ==="; df -h / | tail -1

echo; echo "=== deps ==="
pip install -q --upgrade pip
pip install -q "transformers>=4.44" "accelerate>=0.30" huggingface_hub numpy scipy

echo; echo "=== repo ==="
cd /workspace 2>/dev/null || cd ~
rm -rf Virtual-Mouse-embryo
git clone -q --branch claude/cellgemma-ood-v1 \
  https://github.com/CharithL/Virtual-Mouse-embryo.git
cd Virtual-Mouse-embryo/cellgemma_ood_v1

echo; echo "=== scorer self-test (no GPU, no model) ==="
python -m unittest -q test_metric

echo; echo "=== fetching CellGemma (~8 GB) ==="
export HF_HUB_ENABLE_HF_TRANSFER=0
python - <<'PY'
from huggingface_hub import snapshot_download, list_repo_files
MID = "google/cellgemma-e4b"
files = list_repo_files(MID)
print(f"\n--- {len(files)} files in {MID} ---")
for f in sorted(files):
    print("  ", f)
p = snapshot_download(MID)
print("\nlocal path:", p)
PY

echo; echo "############################################################"
echo "### ANSWER THESE THREE, THEN adapter.py CAN BE FINISHED   ###"
echo "############################################################"
python - <<'PY'
import json, glob, os
from huggingface_hub import snapshot_download
p = snapshot_download("google/cellgemma-e4b")

print("\n=== CHECK 1: input shape - the model card's own usage example ===")
for name in ("README.md", "MODEL_CARD.md"):
    f = os.path.join(p, name)
    if os.path.exists(f):
        print(open(f, encoding="utf-8").read()[:6000])
        break
else:
    print("no README in the snapshot; read the card on huggingface.co")

print("\n=== CHECK 2: residual or absolute - decoder files and any config ===")
for f in sorted(glob.glob(os.path.join(p, "**", "*.json"), recursive=True)):
    rel = os.path.relpath(f, p)
    if "tokenizer" in rel:
        continue
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    keys = list(d)[:25] if isinstance(d, dict) else type(d).__name__
    print(f"\n-- {rel}\n   {keys}")
    if isinstance(d, dict):
        for k in d:
            if any(w in k.lower() for w in ("residual", "mean", "shift", "baseline", "decoder", "output")):
                print(f"   >>> {k} = {str(d[k])[:200]}")

print("\n=== CHECK 3: decoders shipped, and are gene symbols single tokens? ===")
print("decoder-looking paths:")
for f in sorted(glob.glob(os.path.join(p, "**", "*"), recursive=True)):
    rel = os.path.relpath(f, p)
    if os.path.isdir(f) and rel.count(os.sep) <= 1 and rel != ".":
        print("  dir:", rel)
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(p)
    print("\nvocab size:", len(tok))
    for g in ["MAPT", "GPNMB", "SOX2", "DCX", "NEUROD1", "ACTB"]:
        ids = tok.encode(g, add_special_tokens=False)
        print(f"  {g:9} -> {len(ids)} token(s) {ids[:4]}")
except Exception as e:
    print("tokenizer load failed:", type(e).__name__, e)
PY

echo
echo "############################################################"
echo "Copy everything under the three CHECK headings back to the"
echo "chat. adapter.py gets written from it, then:"
echo "  python run.py --approved && git add -A && git commit && git push"
echo "  python score.py"
echo "############################################################"
