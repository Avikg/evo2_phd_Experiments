#!/usr/bin/env python3
"""
Evo2-7B Variant Effect Prediction (VEP)
FINAL CLEAN VERSION

- Native Evo2 (StripedHyena)
- Batched log-likelihood scoring
- bf16-safe
- Length-normalized delta
"""

import argparse
import os
import sys
import time
import itertools
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)

# =============================================================================
# Logging
# =============================================================================

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / f"{Path(__file__).stem}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# =============================================================================
# Padding + Scoring
# =============================================================================

PAD_TOKEN_ID = 0  # safe for Evo2 CharTokenizer


def pad_batch(token_lists, device):
    max_len = max(len(t) for t in token_lists)
    bsz = len(token_lists)

    ids = torch.full((bsz, max_len), PAD_TOKEN_ID, device=device, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), device=device, dtype=torch.float32)

    for i, t in enumerate(token_lists):
        ids[i, :len(t)] = torch.tensor(t, device=device)
        mask[i, :len(t)] = 1.0

    return ids, mask


@torch.no_grad()
def evo2_logprob_batch(model, input_ids, attention_mask):
    out = model(input_ids)
    logits = out[0] if isinstance(out, tuple) else out.logits
    log_probs = F.log_softmax(logits, dim=-1)

    targets = input_ids[:, 1:]
    context = log_probs[:, :-1, :]
    mask = attention_mask[:, 1:].to(context.dtype)

    token_logp = context.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp * mask

    return token_logp.sum(dim=1)


def score_batch(model, device, ref_seqs, var_seqs):
    tokenizer = model.tokenizer
    core = model.model

    ref_tok = [tokenizer.tokenize(s) for s in ref_seqs]
    var_tok = [tokenizer.tokenize(s) for s in var_seqs]

    ref_ids, ref_mask = pad_batch(ref_tok, device)
    var_ids, var_mask = pad_batch(var_tok, device)

    ref_lp = evo2_logprob_batch(core, ref_ids, ref_mask)
    var_lp = evo2_logprob_batch(core, var_ids, var_mask)

    return (
        ref_lp.float().cpu(),
        var_lp.float().cpu(),
    )


# =============================================================================
# Model + Dataset
# =============================================================================

def load_evo2(model_name):
    from evo2 import Evo2

    logger.info(f"Loading Evo2 model: {model_name}")
    evo = Evo2(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    evo.model.to(device).eval()

    with torch.no_grad():
        _ = evo.model(torch.randint(0, 256, (1, 32), device=device))

    logger.info("✅ Evo2 native model ready")
    return evo, device


def load_dataset(split, limit=None, streaming=False):
    from datasets import load_dataset

    ds = load_dataset(
        "GenerTeam/variant-effect-prediction",
        "ClinVar_VEP_results",
        split=split,
        streaming=streaming,
    )

    if limit:
        ds = ds.take(limit) if streaming else ds.select(range(min(limit, len(ds))))

    return ds


# =============================================================================
# Evaluation
# =============================================================================

def evaluate(model, device, dataset, max_samples, batch_size):
    preds, scores, labels, rows = [], [], [], []

    batch_ref, batch_var, batch_meta = [], [], []

    processed = 0
    start = time.time()

    def flush():
        nonlocal processed

        if not batch_ref:
            return

        ref_lp, var_lp = score_batch(model, device, batch_ref, batch_var)

        for i in range(len(batch_meta)):
            meta = batch_meta[i]
            ref_s = ref_lp[i].item()
            var_s = var_lp[i].item()

            # ✅ length-normalized delta (IMPORTANT)
            delta = (var_s / len(batch_var[i])) - (ref_s / len(batch_ref[i]))

            pred = 1 if delta < 0 else 0

            preds.append(pred)
            scores.append(delta)
            labels.append(meta["label"])

            rows.append({
                "variant_id": meta["id"],
                "gene": meta["gene"],
                "delta": delta,
                "prediction": pred,
                "label": meta["label"],
            })

        processed += len(batch_ref)
        batch_ref.clear()
        batch_var.clear()
        batch_meta.clear()

        if processed % 512 == 0:
            rate = processed / (time.time() - start)
            logger.info(f"Processed {processed} variants ({rate:.1f}/s)")

    iterator = dataset if max_samples is None else itertools.islice(dataset, max_samples)

    for i, v in enumerate(tqdm(iterator)):
        ref = v.get("sequence", "")
        var = v.get("variant_sequence") or v.get("mutated_sequence")

        if not ref or not var:
            continue

        label = v.get("label", 0)
        if isinstance(label, str):
            label = 1 if "pathogenic" in label.lower() else 0

        batch_ref.append(ref)
        batch_var.append(var)
        batch_meta.append({
            "id": v.get("id", f"var_{i}"),
            "gene": v.get("gene", "NA"),
            "label": int(label),
        })

        if len(batch_ref) >= batch_size:
            flush()

    flush()

    return np.array(preds), np.array(scores), np.array(labels), pd.DataFrame(rows)


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(y_true, y_pred, scores):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "auc_roc": roc_auc_score(y_true, scores),
        "auc_pr": average_precision_score(y_true, scores),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="evo2_7b_base")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--streaming", action="store_true")
    args = ap.parse_args()

    model, device = load_evo2(args.model)
    dataset = load_dataset(args.split, args.samples, args.streaming)

    preds, scores, labels, df = evaluate(
        model, device, dataset, args.samples, args.batch_size
    )

    metrics = compute_metrics(labels, preds, scores)
    print(pd.DataFrame([metrics]))

    out = Path("output")
    out.mkdir(exist_ok=True)
    df.to_csv(out / "variant_predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(out / "metrics.csv", index=False)

    print("✅ Evaluation complete")


if __name__ == "__main__":
    main()
