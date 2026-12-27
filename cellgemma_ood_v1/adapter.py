"""The CellGemma call. UNVERIFIED -- see the warning below.

Everything else in this folder was tested without a GPU. This file was not:
no machine in the session that wrote it could reach huggingface.co or hold an
8 GB model, so the call below is written from the published model card and has
never been executed.

BEFORE THE RUN, check three things against google/cellgemma-e4b on Hugging Face
and fix this file if they differ. Record what you found in PROTOCOL.md.

  1. Input shape. The card describes a cell as its ~1,000 most-expressed genes
     plus the intervention. Confirm the ordering, the gene-symbol namespace and
     how the intervention is passed (SMILES for compounds, symbol for CRISPR).
  2. Output shape. CellGemma predicts the RESIDUAL from a mean shift, as a
     ranked list -- not an absolute expression vector. Confirm whether the
     decoder returns the residual alone or residual + mean shift, and set
     RETURNS_RESIDUAL_ONLY accordingly. Getting this wrong inverts the test.
  3. Decoder choice. The repo ships separate decoders (tahoe, l1000, sciplex,
     norman, replogle, vcc, parse, dong, tisch, emeraldbay, nadig). None was
     fitted on neurons. Pick one, name it in PROTOCOL.md, and do not change it
     after seeing a score.
"""
RETURNS_RESIDUAL_ONLY = False  # ANSWERED: the ExpressionDecoder returns LFC directly

MODEL_ID = "google/cellgemma-e4b"
DECODER = "tahoe"              # ANSWERED: 14 shipped; none neuronal. See PROTOCOL.md.


def load(model_id=MODEL_ID, decoder=DECODER, device="cuda"):
    """Load CellGemma once. Returns whatever predict() needs."""
    if decoder is None:
        raise ValueError("set DECODER in adapter.py and record it in PROTOCOL.md")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device)
    model.eval()
    return {"model": model, "tokenizer": tok, "decoder": decoder}


def predict(handle, control_profile, intervention, genes, mean_shift=None):
    """Predicted differential expression for one perturbation.

    control_profile : (n_genes,) baseline expression for the cell state
    intervention    : dict, e.g. {"kind": "crispr", "target": "MAPT"}
                      or {"kind": "compound", "smiles": "CC(=O)..."}
    genes           : list of gene symbols, same order as control_profile
    mean_shift      : (n_genes,) to add when the decoder returns the residual
                      alone. Must be the SAME baseline the scorer uses.

    Returns (n_genes,) predicted delta, aligned to `genes`.
    """
    raise NotImplementedError(
        "Fill this in against the model card before running. The three checks "
        "at the top of this file decide whether the result means anything."
    )
