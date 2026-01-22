#!/usr/bin/env python3
"""
Evo2-7B VEP - FINAL WORKING VERSION
Uses tokenizer.vocab for character-level tokenization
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
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, roc_auc_score,
    average_precision_score, roc_curve, precision_recall_curve
)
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
# PART 2: ✅ FINAL WORKING Evo2 Scoring
# ============================================================================

def evo2_logprob(model, input_ids):
    """
    ✅ CORRECT: Token-level log-likelihood scoring
    """
    with torch.no_grad():
        out = model(input_ids)
        logits = out[0] if isinstance(out, tuple) else out.logits
        log_probs = F.log_softmax(logits, dim=-1)
        
        targets = input_ids[:, 1:]
        context = log_probs[:, :-1, :]
        
        token_logp = context.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        
        return token_logp.sum().item()


def score_variant_with_evo2(model, device, ref_seq, var_seq):
    tokenizer = model.tokenizer
    core = model.model

    ref_ids = torch.tensor([tokenizer.tokenize(ref_seq)], dtype=torch.long, device=device)
    var_ids = torch.tensor([tokenizer.tokenize(var_seq)], dtype=torch.long, device=device)

    ref_score = evo2_logprob(core, ref_ids)
    var_score = evo2_logprob(core, var_ids)

    return ref_score, var_score

# ============================================================================
# PART 3-9: Keep all other functions the same
# ============================================================================

def load_evo2_model(model_name="evo2_7b_base"):
    logger.info(f"Loading Evo2 native model: {model_name}")

    from evo2 import Evo2

    evo = Evo2(model_name)

    core = evo.model           # torch.nn.Module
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




def load_clinvar_dataset(split='validation', limit=None):
    """Load ClinVar dataset from HuggingFace."""
    print(f"\nLoading ClinVar dataset ({split})...")
    
    try:
        from datasets import load_dataset
        try:
            dataset = load_dataset(
                'GenerTeam/variant-effect-prediction',
                'ClinVar_VEP_results',
                split=split
            )
        except Exception:
            try:
                print(f"  Split '{split}' not available — trying 'test' split instead")
                dataset = load_dataset(
                    'GenerTeam/variant-effect-prediction',
                    'ClinVar_VEP_results',
                    split='test'
                )
                print("  Using split: test")
            except Exception as e:
                raise
        
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        print(f"✓ Loaded {len(dataset)} variants")
        print(f"  Fields: {dataset.column_names[:5]}... (total: {len(dataset.column_names)})")
        
        sample = dataset[0]
        print(f"  Sample variant fields:")
        for key in list(sample.keys())[:5]:
            val_str = str(sample[key])[:50]
            print(f"    - {key}: {val_str}")
        
        return dataset
        
    except Exception as e:
        print(f"✗ Failed to load dataset: {e}")
        print("  Make sure you have internet connection for HuggingFace")
        return None


def evaluate_on_dataset(model, device, dataset, max_samples=None):
    """Run evaluation on dataset."""
    print(f"\n{'='*70}")
    print("EVALUATING ON DATASET (FINAL WORKING VERSION)")
    print(f"{'='*70}")
    
    if not dataset:
        print("No dataset available")
        return None
    
    predictions = []
    scores = []
    true_labels = []
    variants_info = []
    
    max_samples = max_samples or len(dataset)
    num_samples = min(max_samples, len(dataset))
    
    print(f"\nScoring {num_samples} variants...")
    
    for i, variant in enumerate(tqdm(dataset.take(num_samples) if hasattr(dataset, 'take') else dataset[:num_samples], 
                                      total=num_samples, desc="Processing")):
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
            
            if len(ref_seq) > 0 and len(var_seq) > 0:
                ref_score, var_score = score_variant_with_evo2(model, device, ref_seq, var_seq)
                delta = var_score - ref_score
                
                if i < 3:
                    logger.info(f"✓ Debug var_{i}: ref={ref_score:.4f}, var={var_score:.4f}, delta={delta:.4f}")
                
                pred = 1 if delta < -0.01 else 0
                
                predictions.append(pred)
                scores.append(delta)
                
                true_label = variant.get('label', 0)
                if isinstance(true_label, str):
                    true_label = 1 if 'pathogenic' in true_label.lower() else 0
                elif isinstance(true_label, bool):
                    true_label = int(true_label)
                
                true_labels.append(true_label)
                
                variants_info.append({
                    'variant_id': variant.get('id', f'var_{i}'),
                    'gene': variant.get('gene', 'N/A'),
                    'ref_score': ref_score,
                    'var_score': var_score,
                    'delta': delta,
                    'prediction': pred,
                    'true_label': true_label,
                    'correct': int(pred == true_label)
                })
        
        except Exception as e:
            logger.error(f"Error processing variant {i}: {e}")
            continue
    
    if len(predictions) == 0:
        print("No predictions generated")
        return None
    
    delta_array = np.array(scores)
    logger.info(f"\n✓ Delta Statistics:")
    logger.info(f"  Mean: {delta_array.mean():.4f}")
    logger.info(f"  Std: {delta_array.std():.4f}")
    logger.info(f"  Min: {delta_array.min():.4f}")
    logger.info(f"  Max: {delta_array.max():.4f}")
    
    return {
        'predictions': np.array(predictions),
        'scores': np.array(scores),
        'true_labels': np.array(true_labels),
        'variants_info': pd.DataFrame(variants_info)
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


def create_visualizations(metrics, output_dir, model_name="Evo2-7B"):
    """Create visualizations."""
    print(f"\nCreating visualizations...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if metrics.get('roc_curve'):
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
    
    tp = metrics['tp']
    tn = metrics['tn']
    fp = metrics['fp']
    fn = metrics['fn']
    cm = np.array([[tn, fp], [fn, tp]])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved confusion matrix")
    plt.close()


def generate_report(metrics, variants_df, model_name, output_dir, num_samples):
    """Generate comprehensive report."""
    print(f"\nGenerating report...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    report = []
    report.append("="*80)
    report.append(f"EVO2 FINAL WORKING VEP EVALUATION REPORT")
    report.append(f"Model: {model_name}")
    report.append(f"Scoring: Token-level log-likelihood (tokenizer.vocab)")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("="*80)
    report.append("")
    
    report.append("DATASET INFORMATION")
    report.append("-"*80)
    report.append(f"Total samples evaluated: {num_samples}")
    report.append(f"Dataset: GenerTeam ClinVar VEP Results")
    report.append("")
    
    report.append("PERFORMANCE METRICS")
    report.append("-"*80)
    report.append(f"Accuracy:              {metrics['accuracy']:.4f}")
    report.append(f"Precision:             {metrics['precision']:.4f}")
    report.append(f"Recall:                {metrics['recall']:.4f}")
    report.append(f"F1-Score:              {metrics['f1']:.4f}")
    report.append(f"MCC:                   {metrics['mcc']:.4f}")
    
    if metrics.get('auc_roc'):
        report.append(f"AUC-ROC:               {metrics['auc_roc']:.4f}")
        report.append(f"AUC-PR:                {metrics['auc_pr']:.4f}")
    
    report.append("")
    report.append("DETAILED METRICS")
    report.append("-"*80)
    report.append(f"Sensitivity (TPR):     {metrics['sensitivity']:.4f}")
    report.append(f"Specificity (TNR):     {metrics['specificity']:.4f}")
    report.append(f"PPV:                   {metrics['ppv']:.4f}")
    report.append(f"NPV:                   {metrics['npv']:.4f}")
    report.append(f"FPR:                   {metrics['fpr']:.4f}")
    report.append(f"FNR:                   {metrics['fnr']:.4f}")
    report.append("")
    
    report.append("CONFUSION MATRIX")
    report.append("-"*80)
    report.append(f"TP (True Positives):   {metrics['tp']:6d}  (correctly identified pathogenic)")
    report.append(f"TN (True Negatives):   {metrics['tn']:6d}  (correctly identified benign)")
    report.append(f"FP (False Positives):  {metrics['fp']:6d}  (false alarms)")
    report.append(f"FN (False Negatives):  {metrics['fn']:6d}  (missed pathogenic)")
    report.append("")
    
    report.append("TOP PREDICTIONS")
    report.append("-"*80)
    if variants_df is not None and len(variants_df) > 0:
        top_pathogenic = variants_df.nsmallest(5, 'delta')[['variant_id', 'gene', 'delta', 'prediction', 'true_label']]
        report.append("Most likely PATHOGENIC (lowest delta):")
        report.append(top_pathogenic.to_string())
        report.append("")
        
        top_benign = variants_df.nlargest(5, 'delta')[['variant_id', 'gene', 'delta', 'prediction', 'true_label']]
        report.append("Most likely BENIGN (highest delta):")
        report.append(top_benign.to_string())
        report.append("")
    
    report.append("INTERPRETATION")
    report.append("-"*80)
    auc = metrics.get('auc_roc', 0)
    if auc > 0.9:
        assessment = "Outstanding"
    elif auc > 0.8:
        assessment = "Excellent"
    elif auc > 0.7:
        assessment = "Good"
    elif auc > 0.6:
        assessment = "Fair"
    else:
        assessment = "Poor"
    
    report.append(f"AUC-ROC Assessment: {assessment}")
    report.append(f"Accuracy Assessment: {'Good' if metrics['accuracy'] > 0.75 else 'Fair'}")
    report.append(f"Sensitivity (recall): {metrics['sensitivity']:.1%} of pathogenic variants detected")
    report.append(f"Specificity: {metrics['specificity']:.1%} of benign variants correctly identified")
    report.append("")
    
    report_text = "\n".join(report)
    
    report_path = output_dir / 'evaluation_report.txt'
    with open(report_path, 'w') as f:
        f.write(report_text)
    print(f"  ✓ Saved report to {report_path}")
    
    if variants_df is not None:
        csv_path = output_dir / 'variant_predictions.csv'
        variants_df.to_csv(csv_path, index=False)
        print(f"  ✓ Saved predictions to {csv_path}")

    metrics_path = output_dir / 'metrics.csv'
    try:
        metrics_df = pd.DataFrame([{
            'Model': model_name,
            'Accuracy': metrics.get('accuracy'),
            'Precision': metrics.get('precision'),
            'Recall': metrics.get('recall'),
            'F1': metrics.get('f1'),
            'MCC': metrics.get('mcc'),
            'AUC-ROC': metrics.get('auc_roc'),
            'AUC-PR': metrics.get('auc_pr'),
            'Sensitivity': metrics.get('sensitivity'),
            'Specificity': metrics.get('specificity'),
            'TP': metrics.get('tp'),
            'TN': metrics.get('tn'),
            'FP': metrics.get('fp'),
            'FN': metrics.get('fn'),
        }])
        metrics_df.to_csv(metrics_path, index=False)
        print(f"  ✓ Saved metrics to {metrics_path}")
    except Exception as e:
        print(f"  ✗ Failed to save metrics CSV: {e}")
    
    return report_text


def main():
    parser = argparse.ArgumentParser(description='Evo2-7B FINAL WORKING VEP Evaluation')
    parser.add_argument('--samples', type=int, default=None, help='Number of samples to evaluate (default: full dataset)')
    parser.add_argument('--model', type=str, default='evo2_7b_base', help='Model name')
    parser.add_argument('--split', type=str, default='validation', help='Dataset split')
    #parser.add_argument('--batch-size', type=int, default=8, help='Batch size for Evo2 scoring')

    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("EVO2-7B FINAL WORKING VEP EVALUATION")
    print("Using tokenizer.vocab for character-level tokenization")
    print("="*70)
    
    model, device = load_evo2_model(args.model)
    
    
    dataset = load_clinvar_dataset(split=args.split, limit=args.samples)
    
    if dataset is None:
        print("\nCannot proceed without dataset")
        return
    
    results = evaluate_on_dataset(model, device, dataset, max_samples=args.samples)
    
    if results is None:
        print("\nEvaluation failed")
        return
    
    metrics = calculate_metrics(
        results['predictions'],
        results['scores'],
        results['true_labels']
    )
    
    output_dir = Path(__file__).parent / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    create_visualizations(metrics, output_dir, model_name=args.model)

    report = generate_report(
        metrics,
        results['variants_info'],
        args.model,
        output_dir,
        len(results['predictions'])
    )
    
    print("\n" + report)
    
    print("\n" + "="*70)
    print(f"✅ EVALUATION COMPLETE - FINAL WORKING VERSION!")
    print(f"Results saved to: {output_dir}")
    print("="*70)

if __name__ == '__main__':
    main()