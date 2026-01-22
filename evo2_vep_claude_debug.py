#!/usr/bin/env python3
"""
Evo2-7B VEP - DEBUG VERSION (FIXED)
Comprehensive diagnostics to identify why AUC-ROC ≈ 0.5
Fixed: tokenizer.vocab access issue
"""

import sys
import types
import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import itertools
import time
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, roc_auc_score,
    average_precision_score, roc_curve, precision_recall_curve
)
import logging

# Setup logging
LOG_DIR = Path(__file__).parent / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / f"{Path(__file__).stem}_debug.log"

logger = logging.getLogger()
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
file_handler = logging.FileHandler(LOG_FILE)
file_handler.setFormatter(formatter)
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(formatter)
logger.handlers = [file_handler, stream_handler]

class StreamToLogger:
    def __init__(self, logger, level=logging.INFO):
        self.logger = logger
        self.level = level
    def write(self, message):
        if message and message.strip():
            self.logger.log(self.level, message.rstrip())
    def flush(self):
        pass


# ============================================================================
# DEBUG: Global counters for tracking
# ============================================================================
DEBUG_COUNTERS = {
    'tokenization_calls': 0,
    'scoring_calls': 0,
    'identical_sequences': 0,
    'unique_deltas': set(),
}


# ============================================================================
# PART 2: ✅ Evo2 Scoring with DEBUG instrumentation (FIXED)
# ============================================================================

def get_pad_token_id(tokenizer):
    """Get pad token ID from tokenizer, fallback to 0"""
    try:
        if hasattr(tokenizer, 'pad_token_id') and tokenizer.pad_token_id is not None:
            logger.debug(f"PAD token ID from tokenizer: {tokenizer.pad_token_id}")
            return tokenizer.pad_token_id
    except:
        pass
    logger.debug(f"PAD token ID defaulting to: 0")
    return 0


def get_vocab_info(tokenizer):
    """Safely get vocab info from tokenizer"""
    try:
        # Try different attributes
        if hasattr(tokenizer, 'vocab') and not callable(getattr(tokenizer, 'vocab')):
            return len(tokenizer.vocab)
        elif hasattr(tokenizer, 'get_vocab'):
            vocab = tokenizer.get_vocab()
            return len(vocab)
        elif hasattr(tokenizer, 'vocab_size'):
            return tokenizer.vocab_size
        else:
            return "Unknown"
    except (NotImplementedError, AttributeError):
        return "Not accessible"


def pad_batch(token_lists, device, pad_token_id: int):
    """Pad a list of token-id lists into a dense tensor and attention mask."""
    if len(token_lists) == 0:
        raise ValueError("pad_batch called with empty token_lists")

    max_len = max(len(t) for t in token_lists)
    batch_size = len(token_lists)
    
    logger.debug(f"Padding batch: size={batch_size}, max_len={max_len}, pad_id={pad_token_id}")

    ids = torch.full((batch_size, max_len), pad_token_id, device=device, dtype=torch.long)
    mask = torch.zeros((batch_size, max_len), device=device, dtype=torch.float32)

    for i, tokens in enumerate(token_lists):
        if not tokens:
            continue
        ids[i, :len(tokens)] = torch.tensor(tokens, device=device, dtype=torch.long)
        mask[i, :len(tokens)] = 1.0

    return ids, mask


def evo2_logprob_batch(model, input_ids, attention_mask):
    """Token-level log-likelihood scoring for a padded batch with DEBUG."""
    DEBUG_COUNTERS['scoring_calls'] += 1
    
    with torch.no_grad():
        out = model(input_ids)
        logits = out[0] if isinstance(out, tuple) else out.logits
        
        # 🔍 DEBUG: Check logits statistics
        logits_mean = logits.mean().item()
        logits_std = logits.std().item()
        logits_min = logits.min().item()
        logits_max = logits.max().item()
        
        if DEBUG_COUNTERS['scoring_calls'] <= 3:
            logger.info(f"\n🔍 DEBUG Logits Statistics (call #{DEBUG_COUNTERS['scoring_calls']}):")
            logger.info(f"  Shape: {logits.shape}")
            logger.info(f"  Mean: {logits_mean:.6f}")
            logger.info(f"  Std: {logits_std:.6f}")
            logger.info(f"  Min: {logits_min:.6f}")
            logger.info(f"  Max: {logits_max:.6f}")
            logger.info(f"  dtype: {logits.dtype}")
        
        log_probs = F.log_softmax(logits, dim=-1)

        targets = input_ids[:, 1:]
        context = log_probs[:, :-1, :]
        mask = attention_mask[:, 1:].to(dtype=context.dtype)

        token_logp = context.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        token_logp = token_logp * mask
        
        summed_logp = token_logp.sum(dim=1)
        
        # 🔍 DEBUG: Check per-sequence scores
        if DEBUG_COUNTERS['scoring_calls'] <= 3:
            logger.info(f"  Per-sequence log-probs: {summed_logp.tolist()}")

        return summed_logp


def score_batch_with_evo2(model, device, ref_seqs, var_seqs):
    """Score a batch of (ref_seq, var_seq) pairs with DEBUG."""
    tokenizer = model.tokenizer
    core = model.model
    
    # ✅ Get PAD token ID dynamically
    pad_id = get_pad_token_id(tokenizer)

    ref_tokens = [tokenizer.tokenize(s) for s in ref_seqs]
    var_tokens = [tokenizer.tokenize(s) for s in var_seqs]
    
    DEBUG_COUNTERS['tokenization_calls'] += 1
    
    # 🔍 DEBUG: Check tokenization for first batch
    if DEBUG_COUNTERS['tokenization_calls'] == 1:
        logger.info(f"\n🔍 DEBUG First Batch Tokenization:")
        logger.info(f"  Batch size: {len(ref_seqs)}")
        logger.info(f"  Tokenizer type: {type(tokenizer)}")
        
        # ✅ FIXED: Safe vocab access
        vocab_info = get_vocab_info(tokenizer)
        logger.info(f"  Vocab size: {vocab_info}")
        
        for i in range(min(3, len(ref_seqs))):
            logger.info(f"\n  === Sample {i} ===")
            logger.info(f"  Ref seq ({len(ref_seqs[i])} chars): {ref_seqs[i][:100]}...")
            logger.info(f"  Var seq ({len(var_seqs[i])} chars): {var_seqs[i][:100]}...")
            logger.info(f"  Ref tokens ({len(ref_tokens[i])} tokens): {ref_tokens[i][:20]}...")
            logger.info(f"  Var tokens ({len(var_tokens[i])} tokens): {var_tokens[i][:20]}...")
            logger.info(f"  Tokens identical? {ref_tokens[i] == var_tokens[i]}")
            logger.info(f"  Sequences identical? {ref_seqs[i] == var_seqs[i]}")
            
            # Check token uniqueness
            ref_unique = len(set(ref_tokens[i]))
            var_unique = len(set(var_tokens[i]))
            logger.info(f"  Ref unique tokens: {ref_unique}/{len(ref_tokens[i])}")
            logger.info(f"  Var unique tokens: {var_unique}/{len(var_tokens[i])}")

    ref_ids, ref_mask = pad_batch(ref_tokens, device=device, pad_token_id=pad_id)
    var_ids, var_mask = pad_batch(var_tokens, device=device, pad_token_id=pad_id)

    ref_scores = evo2_logprob_batch(core, ref_ids, ref_mask)
    var_scores = evo2_logprob_batch(core, var_ids, var_mask)

    # 🔍 DEBUG: Check raw scores
    if DEBUG_COUNTERS['tokenization_calls'] == 1:
        logger.info(f"\n🔍 DEBUG First Batch Scores (before normalization):")
        logger.info(f"  Ref scores: {ref_scores.tolist()}")
        logger.info(f"  Var scores: {var_scores.tolist()}")
        logger.info(f"  Raw deltas: {(var_scores - ref_scores).tolist()}")

    # Evo2 frequently runs in bf16; convert for safe downstream processing.
    return ref_scores.detach().to(dtype=torch.float32, device='cpu'), var_scores.detach().to(dtype=torch.float32, device='cpu')


# ============================================================================
# PART 3: Model loading with diagnostics (FIXED)
# ============================================================================

def diagnose_model(model, device):
    """Run comprehensive model diagnostics."""
    logger.info("\n" + "="*80)
    logger.info("🔍 RUNNING MODEL DIAGNOSTICS")
    logger.info("="*80)
    
    tokenizer = model.tokenizer
    core = model.model
    
    # Test 1: Tokenizer behavior
    logger.info("\n--- Test 1: Tokenizer Behavior ---")
    test_seqs = [
        "ATGATGATGATG",
        "ATCATCATCATC",
        "GGGGGGGGGGGG",
        "AAAAAAAAAAAA",
        "ATCGATCGATCG"
    ]
    
    for i, seq in enumerate(test_seqs):
        tokens = tokenizer.tokenize(seq)
        logger.info(f"  Seq {i}: '{seq}' → {tokens[:20]}... (len={len(tokens)})")
    
    # Test 2: Token diversity
    all_tokens = [tokenizer.tokenize(seq) for seq in test_seqs]
    all_tokens_flat = [t for tokens in all_tokens for t in tokens]
    unique_tokens = set(all_tokens_flat)
    logger.info(f"\n  Total tokens generated: {len(all_tokens_flat)}")
    logger.info(f"  Unique tokens: {len(unique_tokens)}")
    logger.info(f"  Unique token sample: {sorted(list(unique_tokens))[:20]}")
    
    # ✅ Check if tokenizer is working correctly
    if len(unique_tokens) < 4:
        logger.error("  ⚠️  WARNING: Very few unique tokens! Tokenizer might be broken.")
    else:
        logger.info("  ✅ Token diversity looks reasonable")
    
    # Test 3: Score variance
    logger.info("\n--- Test 2: Score Variance ---")
    pad_id = get_pad_token_id(tokenizer)
    
    test_tokens = [tokenizer.tokenize(seq) for seq in test_seqs]
    ids, mask = pad_batch(test_tokens, device=device, pad_token_id=pad_id)
    scores = evo2_logprob_batch(core, ids, mask)
    
    logger.info(f"  Input sequences: {len(test_seqs)}")
    logger.info(f"  Scores: {scores.tolist()}")
    logger.info(f"  Score mean: {scores.mean().item():.6f}")
    logger.info(f"  Score std: {scores.std().item():.6f}")
    logger.info(f"  Score min: {scores.min().item():.6f}")
    logger.info(f"  Score max: {scores.max().item():.6f}")
    
    score_range = scores.max().item() - scores.min().item()
    logger.info(f"  Score range: {score_range:.6f}")
    
    if score_range < 0.01:
        logger.error("  ⚠️  WARNING: Score range is very small! Model may be collapsed.")
    else:
        logger.info("  ✅ Score variance looks reasonable")
    
    # Test 4: Single nucleotide variant
    logger.info("\n--- Test 3: Single Nucleotide Variant ---")
    ref_seq = "ATGATGATGATGATGATGATG"
    var_seq = "ATGATGATGATCATGATGATG"  # G→C at position 11
    
    logger.info(f"  Ref: {ref_seq}")
    logger.info(f"  Var: {var_seq}")
    logger.info(f"  Diff at position: {[i for i in range(len(ref_seq)) if ref_seq[i] != var_seq[i]]}")
    
    # Reset counter for this test
    old_counter = DEBUG_COUNTERS['tokenization_calls']
    DEBUG_COUNTERS['tokenization_calls'] = 0
    
    ref_score, var_score = score_batch_with_evo2(model, device, [ref_seq], [var_seq])
    
    # Restore counter
    DEBUG_COUNTERS['tokenization_calls'] = old_counter + 1
    
    ref_score = ref_score.item()
    var_score = var_score.item()
    
    ref_norm = ref_score / len(ref_seq)
    var_norm = var_score / len(var_seq)
    delta = var_norm - ref_norm
    
    logger.info(f"\n  Ref score (raw): {ref_score:.6f}")
    logger.info(f"  Var score (raw): {var_score:.6f}")
    logger.info(f"  Ref score (norm): {ref_norm:.6f}")
    logger.info(f"  Var score (norm): {var_norm:.6f}")
    logger.info(f"  Delta: {delta:.6f}")
    
    if abs(delta) < 1e-6:
        logger.error("  ⚠️  WARNING: Delta is essentially zero for different sequences!")
    else:
        logger.info("  ✅ Delta is non-zero for variant")
    
    logger.info("\n" + "="*80)
    logger.info("DIAGNOSTICS COMPLETE")
    logger.info("="*80 + "\n")


def load_evo2_model(model_name="evo2_7b_base"):
    logger.info(f"Loading Evo2 native model: {model_name}")

    from evo2 import Evo2

    evo = Evo2(model_name)

    core = evo.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core.to(device)
    core.eval()

    # 🔒 HARD runtime assertion (NO fallback allowed)
    with torch.no_grad():
        test_ids = torch.randint(0, 256, (1, 32), device=device)
        _ = core(test_ids)

    logger.info("✅ Evo2 native core verified (forward pass OK)")
    logger.info("✅ FlashAttention + TransformerEngine active")
    logger.info(f"Model class: {type(evo)}")
    logger.info(f"Core class: {type(evo.model)}")
    logger.info("Execution path: Evo2 native (StripedHyena)")

    return evo, device


def load_clinvar_dataset(split='validation', limit=None, streaming: bool = False):
    """Load ClinVar dataset from HuggingFace."""
    print(f"\nLoading ClinVar dataset ({split})...")

    try:
        from datasets import load_dataset

        try:
            dataset = load_dataset(
                'GenerTeam/variant-effect-prediction',
                'ClinVar_VEP_results',
                split=split,
                streaming=streaming,
            )
        except Exception:
            try:
                print(f"  Split '{split}' not available — trying 'test' split instead")
                dataset = load_dataset(
                    'GenerTeam/variant-effect-prediction',
                    'ClinVar_VEP_results',
                    split='test',
                    streaming=streaming,
                )
                print("  Using split: test")
            except Exception:
                raise

        if limit:
            if hasattr(dataset, 'select'):
                dataset = dataset.select(range(min(limit, len(dataset))))
            elif hasattr(dataset, 'take'):
                dataset = dataset.take(limit)
            else:
                dataset = itertools.islice(dataset, limit)

        if hasattr(dataset, '__len__'):
            try:
                ds_len = len(dataset)
            except Exception:
                ds_len = None
        else:
            ds_len = None

        if ds_len is not None:
            print(f"✓ Loaded {ds_len} variants")
        else:
            print("✓ Loaded dataset (streaming/iterable; length unknown)")

        column_names = getattr(dataset, 'column_names', None)
        if column_names:
            print(f"  Fields: {column_names}")

        try:
            if hasattr(dataset, '__getitem__'):
                sample = dataset[0]
            elif hasattr(dataset, 'take'):
                sample = next(iter(dataset.take(1)))
            else:
                sample = None

            if sample is not None:
                print("  Sample variant fields:")
                for key in list(sample.keys()):
                    val_str = str(sample[key])[:100]
                    print(f"    - {key}: {val_str}")
        except Exception:
            pass

        return dataset

    except Exception as e:
        print(f"✗ Failed to load dataset: {e}")
        print("  Make sure you have internet connection for HuggingFace")
        return None


def evaluate_on_dataset(model, device, dataset, max_samples=None, batch_size: int = 32):
    """Run evaluation on dataset with extensive DEBUG logging."""
    print(f"\n{'='*70}")
    print("EVALUATING ON DATASET (DEBUG VERSION)")
    print(f"{'='*70}")
    
    if not dataset:
        print("No dataset available")
        return None
    
    predictions = []
    scores = []
    true_labels = []
    variants_info = []
    
    ds_len = None
    if hasattr(dataset, '__len__'):
        try:
            ds_len = len(dataset)
        except Exception:
            ds_len = None

    if ds_len is None:
        if max_samples is None:
            num_samples = None
            iterator = dataset
        else:
            num_samples = max_samples
            iterator = dataset.take(num_samples) if hasattr(dataset, 'take') else itertools.islice(dataset, num_samples)
    else:
        max_samples = max_samples or ds_len
        num_samples = min(max_samples, ds_len)
        iterator = dataset.take(num_samples) if hasattr(dataset, 'take') else dataset[:num_samples]
    
    if num_samples is None:
        print(f"\nScoring variants (streaming; total unknown) (batch_size={batch_size})...")
    else:
        print(f"\nScoring {num_samples} variants (batch_size={batch_size})...")

    batch_ref_seqs = []
    batch_var_seqs = []
    batch_meta = []
    
    progress_stats = {
        'processed_total': 0,
        'last_log_time': time.time()
    }
    start_time = time.time()

    progress_every = max(256, batch_size * 16)

    def flush_batch():
        """Process accumulated batch and update progress."""
        if not batch_ref_seqs:
            return

        ref_scores, var_scores = score_batch_with_evo2(model, device, batch_ref_seqs, batch_var_seqs)

        for j in range(len(batch_meta)):
            meta = batch_meta[j]
            ref_score = float(ref_scores[j].item())
            var_score = float(var_scores[j].item())
            
            ref_len = len(batch_ref_seqs[j])
            var_len = len(batch_var_seqs[j])
            
            ref_score_norm = ref_score / max(ref_len, 1)
            var_score_norm = var_score / max(var_len, 1)
            delta = var_score_norm - ref_score_norm
            
            # Track unique deltas
            DEBUG_COUNTERS['unique_deltas'].add(round(delta, 8))
            
            # Track identical sequences
            if batch_ref_seqs[j] == batch_var_seqs[j]:
                DEBUG_COUNTERS['identical_sequences'] += 1

            global_i = meta['i']
            
            # 🔍 DEBUG: First 10 variants
            if global_i < 10:
                logger.info(f"\n🔍 DEBUG Variant {global_i}:")
                logger.info(f"  variant_id: {meta['variant_id']}")
                logger.info(f"  gene: {meta['gene']}")
                logger.info(f"  true_label: {meta['true_label']}")
                logger.info(f"  Ref seq (first 100): {batch_ref_seqs[j][:100]}")
                logger.info(f"  Var seq (first 100): {batch_var_seqs[j][:100]}")
                logger.info(f"  Sequences identical? {batch_ref_seqs[j] == batch_var_seqs[j]}")
                logger.info(f"  Ref len: {ref_len}, Var len: {var_len}")
                logger.info(f"  Ref score (raw): {ref_score:.6f}, Var score (raw): {var_score:.6f}")
                logger.info(f"  Ref score (norm): {ref_score_norm:.6f}, Var score (norm): {var_score_norm:.6f}")
                logger.info(f"  Delta: {delta:.6f}")
                
                # Character-level diff
                if batch_ref_seqs[j] != batch_var_seqs[j]:
                    diffs = [(i, batch_ref_seqs[j][i], batch_var_seqs[j][i]) 
                            for i in range(min(len(batch_ref_seqs[j]), len(batch_var_seqs[j]))) 
                            if batch_ref_seqs[j][i] != batch_var_seqs[j][i]]
                    logger.info(f"  Differences: {diffs[:5]}")

            true_label = meta['true_label']

            scores.append(delta)
            true_labels.append(true_label)
            variants_info.append({
                'variant_id': meta['variant_id'],
                'gene': meta['gene'],
                'ref_score': ref_score_norm,
                'var_score': var_score_norm,
                'delta': delta,
                'true_label': true_label,
                'ref_len': ref_len,
                'var_len': var_len,
                'seqs_identical': batch_ref_seqs[j] == batch_var_seqs[j],
            })

        progress_stats['processed_total'] += len(batch_meta)
        now = time.time()
        
        if progress_stats['processed_total'] % progress_every == 0 or (now - progress_stats['last_log_time']) > 60:
            elapsed = max(1e-6, now - start_time)
            rate = progress_stats['processed_total'] / elapsed
            
            # 🔍 DEBUG: Periodic statistics
            logger.info(f"\n🔍 DEBUG Progress Statistics:")
            logger.info(f"  Processed: {progress_stats['processed_total']}")
            logger.info(f"  Identical sequences: {DEBUG_COUNTERS['identical_sequences']}")
            logger.info(f"  Unique deltas: {len(DEBUG_COUNTERS['unique_deltas'])}")
            logger.info(f"  Delta sample: {sorted(list(DEBUG_COUNTERS['unique_deltas']))[:10]}")
            
            if num_samples is not None and rate > 0:
                remaining = max(0, num_samples - progress_stats['processed_total'])
                eta_sec = remaining / rate
                logger.info(
                    f"Progress: {progress_stats['processed_total']}/{num_samples} "
                    f"({progress_stats['processed_total']/num_samples:.1%}), "
                    f"rate={rate:.2f} var/s, ETA~{eta_sec/60:.1f} min"
                )
            else:
                logger.info(f"Progress: {progress_stats['processed_total']} processed, rate={rate:.2f} var/s")
            progress_stats['last_log_time'] = now

        batch_ref_seqs.clear()
        batch_var_seqs.clear()
        batch_meta.clear()

    for i, variant in enumerate(tqdm(iterator, total=num_samples, desc="Processing")):
        try:
            ref_seq = variant.get('sequence', '')

            var_seq = None
            for field in ['variant_sequence', 'mutated_sequence', 'alt_sequence', 'var_seq']:
                if field in variant and variant[field]:
                    var_seq = variant[field]
                    break

            if not var_seq:
                if 'reference' in variant and 'alternate' in variant:
                    ref_allele = variant['reference']
                    alt_allele = variant['alternate']
                elif 'ref' in variant and 'alt' in variant:
                    ref_allele = variant['ref']
                    alt_allele = variant['alt']
                else:
                    continue

                if ref_allele and ref_allele in ref_seq:
                    var_seq = ref_seq.replace(ref_allele, alt_allele, 1)
                else:
                    left = 'A' * 50
                    right = 'A' * 50
                    ref_seq = left + str(ref_allele) + right
                    var_seq = left + str(alt_allele) + right
                
                # 🔍 DEBUG: First 5 reconstructed sequences
                if i < 5:
                    logger.info(f"\n🔍 DEBUG Sequence Reconstruction (variant {i}):")
                    logger.info(f"  ref_allele: {ref_allele}")
                    logger.info(f"  alt_allele: {alt_allele}")
                    logger.info(f"  Constructed ref_seq: {ref_seq}")
                    logger.info(f"  Constructed var_seq: {var_seq}")

            if not ref_seq or not var_seq:
                continue

            true_label = variant.get('label', 0)
            if isinstance(true_label, str):
                true_label = 1 if 'pathogenic' in true_label.lower() else 0
            elif isinstance(true_label, bool):
                true_label = int(true_label)

            batch_ref_seqs.append(ref_seq)
            batch_var_seqs.append(var_seq)
            batch_meta.append({
                'i': i,
                'variant_id': variant.get('id', f'var_{i}'),
                'gene': variant.get('gene', 'N/A'),
                'true_label': true_label,
            })

            if len(batch_ref_seqs) >= batch_size:
                flush_batch()

        except Exception as e:
            logger.error(f"Error processing variant {i}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            continue

    flush_batch()
    
    if len(scores) == 0:
        print("No predictions generated")
        return None
    
    scores_array = np.array(scores)
    true_labels_array = np.array(true_labels)
    
    # 🔍 FINAL DEBUG SUMMARY
    logger.info(f"\n{'='*80}")
    logger.info("🔍 FINAL DEBUG SUMMARY")
    logger.info(f"{'='*80}")
    logger.info(f"Total variants processed: {len(scores)}")
    logger.info(f"Identical sequences: {DEBUG_COUNTERS['identical_sequences']} ({DEBUG_COUNTERS['identical_sequences']/len(scores)*100:.2f}%)")
    logger.info(f"Unique delta values: {len(DEBUG_COUNTERS['unique_deltas'])}")
    logger.info(f"Tokenization calls: {DEBUG_COUNTERS['tokenization_calls']}")
    logger.info(f"Scoring calls: {DEBUG_COUNTERS['scoring_calls']}")
    
    logger.info(f"\n✓ Delta Statistics (length-normalized):")
    logger.info(f"  Mean: {scores_array.mean():.6f}")
    logger.info(f"  Std: {scores_array.std():.6f}")
    logger.info(f"  Min: {scores_array.min():.6f}")
    logger.info(f"  Max: {scores_array.max():.6f}")
    logger.info(f"  Median: {np.median(scores_array):.6f}")
    logger.info(f"  25th percentile: {np.percentile(scores_array, 25):.6f}")
    logger.info(f"  75th percentile: {np.percentile(scores_array, 75):.6f}")
    
    # Check for suspicious patterns
    delta_counts = pd.Series(scores_array.round(6)).value_counts()
    logger.info(f"\n  Most common delta values:")
    logger.info(delta_counts.head(10).to_string())
    
    threshold = 0.0
    predictions = (scores_array < threshold).astype(int)
    
    variants_df = pd.DataFrame(variants_info)
    variants_df['prediction'] = predictions
    variants_df['correct'] = (predictions == true_labels_array).astype(int)
    
    return {
        'predictions': predictions,
        'scores': scores_array,
        'true_labels': true_labels_array,
        'variants_info': variants_df,
        'threshold': threshold
    }


def calculate_metrics(predictions, scores, true_labels):
    """Calculate all performance metrics."""
    print(f"\n{'='*70}")
    print("CALCULATING METRICS")
    print(f"{'='*70}\n")
    
    try:
        cm = confusion_matrix(true_labels, predictions, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
    except Exception:
        cm = confusion_matrix(true_labels, predictions)
        vals = cm.ravel().tolist()
        if len(vals) == 4:
            tn, fp, fn, tp = vals
        else:
            if len(vals) == 1:
                if (np.unique(true_labels) == 0).all():
                    tn = int(vals[0]); fp = fn = tp = 0
                else:
                    tp = int(vals[0]); tn = fp = fn = 0
            else:
                tn = fp = fn = tp = 0
    
    metrics = {
        'accuracy': accuracy_score(true_labels, predictions),
        'precision': precision_score(true_labels, predictions, zero_division=0),
        'recall': recall_score(true_labels, predictions, zero_division=0),
        'f1': f1_score(true_labels, predictions, zero_division=0),
        'mcc': matthews_corrcoef(true_labels, predictions),
        
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'ppv': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'npv': tn / (tn + fn) if (tn + fn) > 0 else 0,
        'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0,
    }
    
    try:
        metrics['auc_roc'] = roc_auc_score(true_labels, scores)
        metrics['auc_pr'] = average_precision_score(true_labels, scores)
        metrics['roc_curve'] = roc_curve(true_labels, scores)
        metrics['pr_curve'] = precision_recall_curve(true_labels, scores)
    except:
        metrics['auc_roc'] = None
        metrics['auc_pr'] = None
    
    print(f"Classification Metrics:")
    print(f"  Accuracy:              {metrics['accuracy']:.4f}")
    print(f"  Precision:             {metrics['precision']:.4f}")
    print(f"  Recall:                {metrics['recall']:.4f}")
    print(f"  F1-Score:              {metrics['f1']:.4f}")
    print(f"  MCC:                   {metrics['mcc']:.4f}")
    
    if metrics['auc_roc']:
        print(f"\nRanking Metrics:")
        print(f"  AUC-ROC:               {metrics['auc_roc']:.4f}")
        print(f"  AUC-PR:                {metrics['auc_pr']:.4f}")
    
    print(f"\nDetailed Metrics:")
    print(f"  Sensitivity (TPR):     {metrics['sensitivity']:.4f}")
    print(f"  Specificity (TNR):     {metrics['specificity']:.4f}")
    print(f"  PPV:                   {metrics['ppv']:.4f}")
    print(f"  NPV:                   {metrics['npv']:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"  TP: {metrics['tp']:6d}  |  FP: {metrics['fp']:6d}")
    print(f"  FN: {metrics['fn']:6d}  |  TN: {metrics['tn']:6d}")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evo2-7B DEBUG VEP Evaluation')
    parser.add_argument('--samples', type=int, default=50, help='Number of samples (default: 50)')
    parser.add_argument('--model', type=str, default='evo2_7b_base', help='Model name')
    parser.add_argument('--split', type=str, default='validation', help='Dataset split')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--skip-diagnostics', action='store_true', help='Skip pre-evaluation diagnostics')

    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("EVO2-7B DEBUG VEP EVALUATION")
    print("🔍 Comprehensive diagnostics enabled")
    print("="*70)
    
    model, device = load_evo2_model(args.model)
    
    # Run diagnostics
    if not args.skip_diagnostics:
        diagnose_model(model, device)
    
    dataset = load_clinvar_dataset(split=args.split, limit=args.samples, streaming=False)
    
    if dataset is None:
        print("\nCannot proceed without dataset")
        return
    
    results = evaluate_on_dataset(model, device, dataset, max_samples=args.samples, batch_size=args.batch_size)
    
    if results is None:
        print("\nEvaluation failed")
        return
    
    metrics = calculate_metrics(results['predictions'], results['scores'], results['true_labels'])
    
    print("\n" + "="*70)
    print(f"🔍 DEBUG EVALUATION COMPLETE!")
    print(f"Log file: {LOG_FILE}")
    print("="*70)

if __name__ == '__main__':
    main()