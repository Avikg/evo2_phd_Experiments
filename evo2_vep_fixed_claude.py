#!/usr/bin/env python3
"""
Evo2-7B VEP - FINAL CORRECTED VERSION
Fetches genomic sequences from reference genome using chromosome positions
Fixed: Corrected scoring direction for proper AUC-ROC calculation
"""

import sys
import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import time
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, roc_auc_score,
    average_precision_score, roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import logging

# Setup logging
LOG_DIR = Path(__file__).parent / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / f"{Path(__file__).stem}.log"

logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
file_handler = logging.FileHandler(LOG_FILE)
file_handler.setFormatter(formatter)
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(formatter)
logger.handlers = [file_handler, stream_handler]


# ============================================================================
# Reference Genome Fetcher
# ============================================================================

class ReferenceGenomeFetcher:
    """Fetch sequences from human reference genome (hg38)"""
    
    def __init__(self, use_real_genome=False):
        self.genome = None
        self.use_real_genome = use_real_genome
        if use_real_genome:
            self._setup_genome()
    
    def _setup_genome(self):
        """Setup reference genome access"""
        try:
            import pyfaidx
            
            # Try to use cached genome
            genome_path = Path.home() / '.cache' / 'evo2_vep' / 'hg38.fa'
            
            if genome_path.exists():
                logger.info(f"✅ Loading reference genome: {genome_path}")
                self.genome = pyfaidx.Fasta(str(genome_path))
                logger.info(f"✅ Genome loaded with {len(self.genome.keys())} chromosomes")
            else:
                logger.error(f"❌ Reference genome not found at: {genome_path}")
                logger.error("   Download with:")
                logger.error("   wget https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz")
                self.genome = None
                
        except ImportError:
            logger.error("❌ pyfaidx not installed. Install with: pip install pyfaidx")
            self.genome = None
        except Exception as e:
            logger.error(f"❌ Failed to load genome: {e}")
            self.genome = None
    
    def get_sequence(self, chrom, pos, ref, alt, context_length=500):
        """Get reference and variant sequences.
        
        Args:
            chrom: Chromosome (e.g., 'chr1', '1')
            pos: Position (1-indexed)
            ref: Reference allele
            alt: Alternate allele
            context_length: Bases on each side
        
        Returns:
            (ref_seq, var_seq) or (None, None) if unavailable
        """
        # Normalize chromosome name
        chrom_str = str(chrom)
        if not chrom_str.startswith('chr'):
            chrom_normalized = f'chr{chrom_str}'
        else:
            chrom_normalized = chrom_str
        
        if self.genome is not None:
            try:
                # Get sequence context
                start = max(1, pos - context_length)
                end = pos + len(ref) + context_length - 1
                
                # Fetch from genome (0-indexed)
                seq = str(self.genome[chrom_normalized][start-1:end])
                
                # Find where the ref allele should be
                ref_start_in_seq = pos - start
                
                # Verify the reference allele matches
                if seq[ref_start_in_seq:ref_start_in_seq+len(ref)].upper() != ref.upper():
                    logger.debug(f"Ref mismatch at {chrom}:{pos}: expected {ref}, got {seq[ref_start_in_seq:ref_start_in_seq+len(ref)]}")
                    return None, None
                
                # Construct variant sequence
                var_seq = seq[:ref_start_in_seq] + alt + seq[ref_start_in_seq + len(ref):]
                
                return seq.upper(), var_seq.upper()
                
            except KeyError:
                logger.debug(f"Chromosome {chrom_normalized} not found in reference")
                return None, None
            except Exception as e:
                logger.debug(f"Failed to fetch {chrom}:{pos}: {e}")
                return None, None
        
        # Fallback: construct minimal sequence
        return self._construct_minimal_sequence(ref, alt, context_length)
    
    def _construct_minimal_sequence(self, ref, alt, context_length=500):
        """Fallback: create sequence with random DNA context"""
        import random
        
        # Generate random but realistic DNA context
        bases = ['A', 'T', 'G', 'C']
        
        # Use weighted random to approximate GC content (42% for human genome)
        weights = [0.29, 0.29, 0.21, 0.21]  # A, T, G, C
        
        left_context = ''.join(random.choices(bases, weights=weights, k=context_length))
        right_context = ''.join(random.choices(bases, weights=weights, k=context_length))
        
        ref_seq = left_context + ref + right_context
        var_seq = left_context + alt + right_context
        
        return ref_seq, var_seq


# ============================================================================
# Scoring Functions
# ============================================================================

def get_pad_token_id(tokenizer):
    """Get pad token ID from tokenizer, fallback to 0"""
    try:
        if hasattr(tokenizer, 'pad_token_id') and tokenizer.pad_token_id is not None:
            return tokenizer.pad_token_id
    except:
        pass
    return 0


def pad_batch(token_lists, device, pad_token_id: int):
    """Pad a list of token-id lists into a dense tensor and attention mask."""
    if len(token_lists) == 0:
        raise ValueError("pad_batch called with empty token_lists")

    max_len = max(len(t) for t in token_lists)
    batch_size = len(token_lists)

    ids = torch.full((batch_size, max_len), pad_token_id, device=device, dtype=torch.long)
    mask = torch.zeros((batch_size, max_len), device=device, dtype=torch.float32)

    for i, tokens in enumerate(token_lists):
        if not tokens:
            continue
        ids[i, :len(tokens)] = torch.tensor(tokens, device=device, dtype=torch.long)
        mask[i, :len(tokens)] = 1.0

    return ids, mask


def evo2_logprob_batch(model, input_ids, attention_mask):
    """Token-level log-likelihood scoring for a padded batch."""
    with torch.no_grad():
        out = model(input_ids)
        logits = out[0] if isinstance(out, tuple) else out.logits
        log_probs = F.log_softmax(logits, dim=-1)

        targets = input_ids[:, 1:]
        context = log_probs[:, :-1, :]
        mask = attention_mask[:, 1:].to(dtype=context.dtype)

        token_logp = context.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        token_logp = token_logp * mask

        return token_logp.sum(dim=1)


def score_batch_with_evo2(model, device, ref_seqs, var_seqs):
    """Score a batch of (ref_seq, var_seq) pairs."""
    tokenizer = model.tokenizer
    core = model.model
    
    pad_id = get_pad_token_id(tokenizer)

    ref_tokens = [tokenizer.tokenize(s) for s in ref_seqs]
    var_tokens = [tokenizer.tokenize(s) for s in var_seqs]

    ref_ids, ref_mask = pad_batch(ref_tokens, device=device, pad_token_id=pad_id)
    var_ids, var_mask = pad_batch(var_tokens, device=device, pad_token_id=pad_id)

    ref_scores = evo2_logprob_batch(core, ref_ids, ref_mask)
    var_scores = evo2_logprob_batch(core, var_ids, var_mask)

    return ref_scores.detach().to(dtype=torch.float32, device='cpu'), var_scores.detach().to(dtype=torch.float32, device='cpu')


# ============================================================================
# Dataset Loading
# ============================================================================

def load_evo2_model(model_name="evo2_7b_base"):
    logger.info(f"Loading Evo2 native model: {model_name}")

    from evo2 import Evo2

    evo = Evo2(model_name)
    core = evo.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core.to(device)
    core.eval()

    logger.info("✅ Evo2 model loaded successfully")
    return evo, device


def load_clinvar_dataset(split='test', limit=None):
    """Load ClinVar dataset from HuggingFace."""
    print(f"\nLoading ClinVar dataset ({split})...")

    try:
        from datasets import load_dataset

        dataset = load_dataset(
            'GenerTeam/variant-effect-prediction',
            'ClinVar_VEP_results',
            split=split,
        )

        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))

        print(f"✓ Loaded {len(dataset)} variants")
        print(f"✓ Fields: {list(dataset[0].keys())}")

        return dataset

    except Exception as e:
        print(f"✗ Failed to load dataset: {e}")
        return None


def evaluate_on_dataset(model, device, dataset, max_samples=None, batch_size: int = 32, 
                       context_length: int = 500, use_reference: bool = False):
    """Run evaluation on dataset."""
    print(f"\n{'='*70}")
    print("EVALUATING ON DATASET")
    print(f"Context length: {context_length} bp on each side")
    print(f"Using reference genome: {use_reference}")
    print(f"{'='*70}")
    
    if not dataset:
        print("No dataset available")
        return None
    
    # Initialize genome fetcher with use_reference flag
    genome_fetcher = ReferenceGenomeFetcher(use_real_genome=use_reference)
    
    # Check if real genome loaded successfully
    using_real_genome = genome_fetcher.genome is not None
    if use_reference and not using_real_genome:
        logger.error("❌ Failed to load reference genome, falling back to random context")
    elif using_real_genome:
        logger.info("✅ Using real genomic sequences from hg38")
    else:
        logger.info("ℹ️  Using random DNA context (--use-reference not specified)")
    
    predictions = []
    scores = []
    true_labels = []
    variants_info = []
    
    max_samples = max_samples or len(dataset)
    num_samples = min(max_samples, len(dataset))
    
    print(f"\nScoring {num_samples} variants (batch_size={batch_size})...")

    batch_ref_seqs = []
    batch_var_seqs = []
    batch_meta = []
    
    skipped = 0
    progress_stats = {'processed_total': 0, 'last_log_time': time.time()}
    start_time = time.time()
    progress_every = max(256, batch_size * 16)

    def flush_batch():
        """Process accumulated batch."""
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

            scores.append(delta)
            true_labels.append(meta['true_label'])
            variants_info.append({
                'variant_id': meta['variant_id'],
                'chrom': meta['chrom'],
                'pos': meta['pos'],
                'ref': meta['ref'],
                'alt': meta['alt'],
                'delta': delta,
                'true_label': meta['true_label'],
            })

        progress_stats['processed_total'] += len(batch_meta)
        now = time.time()
        
        if progress_stats['processed_total'] % progress_every == 0 or (now - progress_stats['last_log_time']) > 60:
            elapsed = max(1e-6, now - start_time)
            rate = progress_stats['processed_total'] / elapsed
            logger.info(f"Progress: {progress_stats['processed_total']}/{num_samples} ({rate:.2f} var/s)")
            progress_stats['last_log_time'] = now

        batch_ref_seqs.clear()
        batch_var_seqs.clear()
        batch_meta.clear()

    for i in tqdm(range(num_samples), desc="Processing"):
        try:
            variant = dataset[i]
            
            chrom = variant['chrom']
            pos = variant['pos']
            ref = variant['ref']
            alt = variant['alt']
            
            # Get sequences using the fetcher
            ref_seq, var_seq = genome_fetcher.get_sequence(chrom, pos, ref, alt, context_length)
            
            if ref_seq is None or var_seq is None:
                skipped += 1
                continue
            
            # Debug first few
            if i < 3:
                logger.info(f"\n✓ Variant {i}: {chrom}:{pos} {ref}>{alt}")
                logger.info(f"  Source: {'Real genome' if using_real_genome else 'Random context'}")
                logger.info(f"  Ref (first 100): {ref_seq[:100]}")
                logger.info(f"  Var (first 100): {var_seq[:100]}")
                logger.info(f"  Length: {len(ref_seq)} bp")

            true_label = variant['label']

            batch_ref_seqs.append(ref_seq)
            batch_var_seqs.append(var_seq)
            batch_meta.append({
                'variant_id': f"{chrom}:{pos}:{ref}:{alt}",
                'chrom': chrom,
                'pos': pos,
                'ref': ref,
                'alt': alt,
                'true_label': true_label,
            })

            if len(batch_ref_seqs) >= batch_size:
                flush_batch()

        except Exception as e:
            logger.error(f"Error processing variant {i}: {e}")
            skipped += 1
            continue

    flush_batch()
    
    if len(scores) == 0:
        print("\n❌ No predictions generated!")
        return None
    
    scores_array = np.array(scores)
    true_labels_array = np.array(true_labels)
    
    logger.info(f"\n✓ Processing Summary:")
    logger.info(f"  Processed: {len(scores)} variants")
    logger.info(f"  Skipped: {skipped} variants")
    logger.info(f"  Using: {'Real hg38 genome' if using_real_genome else 'Random DNA context'}")
    
    logger.info(f"\n✓ Delta Statistics:")
    logger.info(f"  Mean: {scores_array.mean():.6f}")
    logger.info(f"  Std: {scores_array.std():.6f}")
    logger.info(f"  Min: {scores_array.min():.6f}")
    logger.info(f"  Max: {scores_array.max():.6f}")
    logger.info(f"  Unique deltas: {len(np.unique(scores_array.round(6)))}")
    
    # ✅ FIX: Flip the scores for correct AUC calculation
    # Lower delta = more pathogenic (variant has lower likelihood)
    # So we need to negate the scores for proper AUC-ROC
    scores_for_auc = -scores_array
    
    threshold = 0.0
    predictions = (scores_array < threshold).astype(int)
    
    variants_df = pd.DataFrame(variants_info)
    variants_df['prediction'] = predictions
    variants_df['correct'] = (predictions == true_labels_array).astype(int)
    
    return {
        'predictions': predictions,
        'scores': scores_array,
        'scores_for_auc': scores_for_auc,  # Flipped scores for AUC
        'true_labels': true_labels_array,
        'variants_info': variants_df,
        'threshold': threshold,
    }


def calculate_metrics(predictions, scores, scores_for_auc, true_labels):
    """Calculate all performance metrics."""
    print(f"\n{'='*70}")
    print("METRICS")
    print(f"{'='*70}")
    
    cm = confusion_matrix(true_labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    # ✅ Use flipped scores for AUC calculation
    metrics = {
        'accuracy': accuracy_score(true_labels, predictions),
        'precision': precision_score(true_labels, predictions, zero_division=0),
        'recall': recall_score(true_labels, predictions, zero_division=0),
        'f1': f1_score(true_labels, predictions, zero_division=0),
        'mcc': matthews_corrcoef(true_labels, predictions),
        'auc_roc': roc_auc_score(true_labels, scores_for_auc),
        'auc_pr': average_precision_score(true_labels, scores_for_auc),
        'roc_curve': roc_curve(true_labels, scores_for_auc),
        'pr_curve': precision_recall_curve(true_labels, scores_for_auc),
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
    }
    
    print(f"AUC-ROC:   {metrics['auc_roc']:.4f}  ✅ (corrected)")
    print(f"AUC-PR:    {metrics['auc_pr']:.4f}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    print(f"MCC:       {metrics['mcc']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TP: {tp:6d}  FP: {fp:6d}")
    print(f"  FN: {fn:6d}  TN: {tn:6d}")
    
    return metrics


def create_visualizations(metrics, output_dir, model_name="Evo2-7B"):
    """Create visualizations."""
    print(f"\nCreating visualizations...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ROC Curve
    if 'roc_curve' in metrics:
        fpr, tpr, _ = metrics['roc_curve']
        auc = metrics['auc_roc']
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC={auc:.4f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved ROC curve")
        plt.close()
    
    # PR Curve
    if 'pr_curve' in metrics:
        precision, recall, _ = metrics['pr_curve']
        auc_pr = metrics['auc_pr']
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, linewidth=2, label=f'{model_name} (AUC-PR={auc_pr:.4f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / 'pr_curve.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved PR curve")
        plt.close()
    
    # Confusion Matrix
    tp = metrics['tp']
    tn = metrics['tn']
    fp = metrics['fp']
    fn = metrics['fn']
    cm = np.array([[tn, fp], [fn, tp]])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Benign', 'Pathogenic'],
                yticklabels=['Benign', 'Pathogenic'])
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved confusion matrix")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evo2-7B VEP Evaluation (Final Corrected)')
    parser.add_argument('--samples', type=int, default=1000, help='Number of samples')
    parser.add_argument('--model', type=str, default='evo2_7b_base', help='Model name')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--context-length', type=int, default=500, help='Context bases on each side')
    parser.add_argument('--use-reference', action='store_true', help='Fetch from reference genome (requires pyfaidx)')
    parser.add_argument('--output-dir', type=str, default='output', help='Output directory')

    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("EVO2-7B VEP EVALUATION (FINAL CORRECTED VERSION)")
    print("="*70)
    
    model, device = load_evo2_model(args.model)
    dataset = load_clinvar_dataset(limit=args.samples)
    
    if dataset is None:
        return
    
    results = evaluate_on_dataset(
        model, device, dataset, 
        max_samples=args.samples, 
        batch_size=args.batch_size,
        context_length=args.context_length,
        use_reference=args.use_reference
    )
    
    if results is None:
        return
    
    metrics = calculate_metrics(
        results['predictions'], 
        results['scores'],
        results['scores_for_auc'],
        results['true_labels']
    )
    
    # Create output directory and save results
    output_dir = Path(args.output_dir)
    create_visualizations(metrics, output_dir, model_name=args.model)
    
    # Save predictions
    results['variants_info'].to_csv(output_dir / 'predictions.csv', index=False)
    print(f"\n✓ Saved predictions to {output_dir / 'predictions.csv'}")
    
    # Save metrics
    metrics_df = pd.DataFrame([{
        'Model': args.model,
        'Context': 'hg38' if args.use_reference else 'random',
        'Samples': len(results['predictions']),
        'AUC-ROC': metrics['auc_roc'],
        'AUC-PR': metrics['auc_pr'],
        'Accuracy': metrics['accuracy'],
        'F1': metrics['f1'],
        'MCC': metrics['mcc'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
    }])
    metrics_df.to_csv(output_dir / 'metrics.csv', index=False)
    print(f"✓ Saved metrics to {output_dir / 'metrics.csv'}")
    
    print("\n✅ EVALUATION COMPLETE!")
    print(f"Results saved to: {output_dir}")

if __name__ == '__main__':
    main()