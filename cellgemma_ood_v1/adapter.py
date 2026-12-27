"""CellGemma two-stage call, written against the model card's own example.

Stage 1 is the language model: it emits ranked residual DEGs as +GENE / -GENE.
Stage 2 is a dataset-specific ExpressionDecoder MLP that turns those ranks into
expression and log-fold change.

THE DECODER IS THE PROBLEM. The card's Best Practices say plainly: "Decoders
don't transfer across assays with different normalization or sequencing
technology... For new assays, retrain a decoder on a small set of matched
data." There is no neuron decoder, and we are not retraining one. So any
Stage-2 number here runs under conditions the authors exclude, and a poor
result could be the decoder rather than the model.

That is why the primary read-out of this test is Stage 1 alone -- the ranked
gene list, scored against the measured ranking, with no decoder in the path.
Stage 2 is computed as a secondary number and reported with the caveat.
"""
import json
import numpy as np

MODEL_ID = "google/cellgemma-e4b"
DECODER = "tahoe"          # widest gene space; see PROTOCOL.md
TEMPERATURE = 0.7          # card: "matches the evaluation setup"
MAX_NEW_TOKENS = 8192

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def _hf_json(filename):
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


def _decoder_class():
    import torch
    from torch import nn

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    return ExpressionDecoder


def load(model_id=MODEL_ID, decoder=DECODER, device="auto"):
    import torch, safetensors.torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map=device, dtype=torch.bfloat16).eval()

    cfg = _hf_json(f"decoders/{decoder}/config.json")
    dec = _decoder_class()(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(safetensors.torch.load_file(
        hf_hub_download(model_id, f"decoders/{decoder}/model.safetensors")))
    mean_deltas = {k.upper(): float(v)
                   for k, v in _hf_json(f"decoders/{decoder}/mean_delta_global.json").items()}
    return {"model": model, "tok": tok, "decoder": dec.eval(),
            "mean_deltas": mean_deltas, "kg": _hf_json("kg_sentences.json")}


def _top_genes(v, genes, k=1000):
    """Top-k expressed genes, highest first, as the card's Source: line."""
    order = np.argsort(v)[::-1]
    ranked = [genes[i] for i in order if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text, genes, ctrl_expr, baseline):
    return (f"{PREAMBLE}\n\n{perturbation_text}\n\n"
            f"Source: {_top_genes(ctrl_expr, genes)}\n\n"
            f"Mean Global prediction: {_top_genes(baseline, genes)}\n"
            "Target: ")


def generate(handle, prompt, seed=None):
    import torch
    tok, model = handle["tok"], handle["model"]
    if seed is not None:
        torch.manual_seed(seed)
    inputs = tok(f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
                 return_tensors="pt", add_special_tokens=False).to(model.device)
    eot_id = tok.convert_tokens_to_ids("<turn|>")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=True, temperature=TEMPERATURE,
                             pad_token_id=tok.pad_token_id,
                             eos_token_id=[tok.eos_token_id, eot_id])
    return tok.decode(out[0, inputs["input_ids"].shape[1]:],
                      skip_special_tokens=True).strip()


def parse_genes(text, gene_to_idx):
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+")]
    down = [t[1:].upper() for t in toks if t.startswith("-")]
    return ([g for g in up if g in gene_to_idx],
            [g for g in down if g in gene_to_idx])


def signed_rank_vector(up, down, genes):
    """STAGE 1 ONLY, no decoder. Rank position as a signed score per gene.

    Earliest up-gene gets the most positive score, earliest down-gene the most
    negative, everything unmentioned zero. This is what the model actually
    says, before any dataset-specific MLP reinterprets it.
    """
    idx = {g: i for i, g in enumerate(genes)}
    v = np.zeros(len(genes), dtype=np.float32)
    for rank, g in enumerate(up):
        v[idx[g]] = len(up) - rank
    for rank, g in enumerate(down):
        v[idx[g]] = -(len(down) - rank)
    return v


def reconstruct(handle, text, genes, ctrl_expr, baseline):
    """STAGE 2. Returns predicted log-fold change. Decoder is out of domain."""
    import torch
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, lst in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(lst):
                i = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[i]); idxs.append(i)
        with torch.no_grad():
            d = handle["decoder"](torch.tensor(feats), torch.tensor(ctrl_vals))
        residual[idxs] = d.cpu().numpy().flatten()
    return (baseline + residual) - ctrl_expr, up, down


def predict(handle, ctrl_expr, intervention, genes, n_samples=5, seed0=0):
    """One perturbation. Returns stage-1 rank vector and stage-2 LFC, averaged.

    Generation samples at temperature 0.7 as the card requires, so a single
    draw is noisy; n_samples averages that down without changing the sampling
    setup the benchmark used.
    """
    md = handle["mean_deltas"]
    keep = [i for i, g in enumerate(genes) if g in md]
    g2 = [genes[i] for i in keep]
    c2 = np.asarray(ctrl_expr, dtype=np.float32)[keep]
    baseline = np.maximum(0.0, c2 + np.array([md[g] for g in g2], dtype=np.float32))

    prompt = build_prompt(describe(handle, intervention), g2, c2, baseline)
    s1 = np.zeros(len(g2), dtype=np.float32)
    s2 = np.zeros(len(g2), dtype=np.float32)
    for s in range(n_samples):
        text = generate(handle, prompt, seed=seed0 + s)
        up, down = parse_genes(text, {g: i for i, g in enumerate(g2)})
        s1 += signed_rank_vector(up, down, g2)
        lfc, _, _ = reconstruct(handle, text, g2, c2, baseline)
        s2 += lfc
    return {"genes": g2, "stage1": s1 / n_samples, "stage2_lfc": s2 / n_samples}


def describe(handle, intervention):
    """Perturbation text in the field formats the card specifies."""
    kind = intervention["kind"]
    if kind == "crispr":
        g = intervention["target"].upper()
        kg = handle["kg"].get(g)
        if kg is None:
            raise KeyError(f"{g} has no knowledge-graph sentence; the card "
                           "requires one for gene knockdowns")
        return f"Gene knockdown: {kg.strip()}"
    if kind == "compound":
        return (f"Drug name: {intervention['name']}\n"
                f"Drug SMILES: {intervention['smiles']}\n"
                f"Concentration: {intervention['concentration']}")
    raise ValueError(f"unknown intervention kind: {kind}")
