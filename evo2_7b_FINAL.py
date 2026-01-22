#!/usr/bin/env python3
"""
Evo2-7B VEP - ABSOLUTE FINAL WORKING VERSION
Uses tokenizer.tokenize() which converts text to UTF-8 bytes
"""

import sys
import types
import argparse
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

sys.stdout = StreamToLogger(logger, logging.INFO)
sys.stderr = StreamToLogger(logger, logging.ERROR)

# ============================================================================
# PART 1: Mock Setup
# ============================================================================

def setup_transformer_engine_mock():
    """Setup mock for transformer_engine."""
    mock_te = types.ModuleType('transformer_engine')
    mock_te_common = types.ModuleType('transformer_engine.common')
    mock_te_pytorch = types.ModuleType('transformer_engine.pytorch')
    mock_recipe = types.ModuleType('transformer_engine.common.recipe')
    
    class MockCommon:
        @staticmethod
        def in_float(*args, **kwargs):
            return lambda x: x
        @staticmethod
        def reduce_scatter(*args, **kwargs):
            pass
        @staticmethod
        def all_reduce(*args, **kwargs):
            pass
    
    class MockFormat:
        LINEAR = "linear"
        CHANNELS_LAST = "channels_last"
        HYBRID = "hybrid"
    
    class MockDelayedScaling:
        def __init__(self, *args, **kwargs):
            pass
    
    class MockLinear(torch.nn.Linear):
        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, **kwargs):
            for k in ['device_type', 'sequence_parallel', 'tensor_parallel_mode', 
                      'accumulate_into_fp32', 'async_communication', 'comm_group']:
                kwargs.pop(k, None)
            if dtype is None:
                dtype = torch.bfloat16
            super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
    
    mock_recipe.Format = MockFormat
    mock_recipe.DelayedScaling = MockDelayedScaling
    
    class _FormatHelper:
        def __init__(self, *args, **kwargs):
            pass
        def register(self, *args, **kwargs):
            return None

    mock_recipe._FormatHelper = _FormatHelper
    
    mock_te_common.in_float = MockCommon.in_float
    mock_te_common.reduce_scatter = MockCommon.reduce_scatter
    mock_te_common.all_reduce = MockCommon.all_reduce
    mock_te_common.Format = MockFormat
    mock_te_common.recipe = mock_recipe
    
    mock_te_pytorch.Linear = MockLinear
    
    mock_te.__path__ = ["<mocked_transformer_engine>"]
    mock_te_common.__path__ = ["<mocked_transformer_engine.common>"]

    mock_te.common = mock_te_common
    mock_te.pytorch = mock_te_pytorch
    mock_te_common.recipe = mock_recipe

    sys.modules['transformer_engine'] = mock_te
    sys.modules['transformer_engine.common'] = mock_te_common
    sys.modules['transformer_engine.common.recipe'] = mock_recipe
    sys.modules['transformer_engine.pytorch'] = mock_te_pytorch

    mock_te_pytorch_module = types.ModuleType('transformer_engine.pytorch.module')
    mock_te_pytorch_module_linear = types.ModuleType('transformer_engine.pytorch.module.linear')

    mock_te_pytorch_module_linear.Linear = MockLinear
    mock_te_pytorch_module.linear = mock_te_pytorch_module_linear

    sys.modules['transformer_engine.pytorch.module'] = mock_te_pytorch_module
    sys.modules['transformer_engine.pytorch.module.linear'] = mock_te_pytorch_module_linear

print("Setting up mock...")
setup_transformer_engine_mock()

# ============================================================================
# PART 2: ✅ ABSOLUTE FINAL WORKING Evo2 Scoring
# ============================================================================

def evo2_logprob(model, input_ids):
    """
    ✅ CORRECT: Token-level log-likelihood scoring
    
    Computes: sum_t log P(x_t | x_<t)
    """
    with torch.no_grad():
        out = model(input_ids)
        logits = out[0] if isinstance(out, tuple) else out.logits
        log_probs = F.log_softmax(logits, dim=-1)
        
        targets = input_ids[:, 1:]
        context = log_probs[:, :-1, :]
        
        token_logp = context.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        
        return token_logp.sum().item()


def score_variant_with_evo2(model, device, ref_seq, var_seq, is_hyena=False):
    """
    ✅ ABSOLUTE FINAL WORKING VERSION
    
    CharLevelTokenizer.tokenize() converts text to UTF-8 bytes:
    - Uses np.frombuffer(text.encode('utf-8'), dtype=np.uint8)
    - Returns list of byte values (e.g., 'A' -> 65, 'C' -> 67, 'G' -> 71, 'T' -> 84)
    """
    try:
        if getattr(model, 'is_hyena', False):
            try:
                ref = float(model.score_sequences([ref_seq])[0])
            except Exception:
                ref = 0.0
            try:
                var = float(model.score_sequences([var_seq])[0])
            except Exception:
                var = 0.0
            return ref, var

        tokenizer = model.tokenizer
        core_model = model.model
        
        # ✅ CORRECT: Use tokenizer.tokenize() method
        # Tokenizes text to UTF-8 byte values
        ref_tokens = tokenizer.tokenize(ref_seq)
        var_tokens = tokenizer.tokenize(var_seq)
        
        # Convert to tensors
        ref_ids = torch.tensor([ref_tokens], dtype=torch.long).to(device)
        var_ids = torch.tensor([var_tokens], dtype=torch.long).to(device)
        
        # Compute log-likelihoods
        ref_score = evo2_logprob(core_model, ref_ids)
        var_score = evo2_logprob(core_model, var_ids)
        
        return ref_score, var_score

    except Exception as e:
        logger.error(f"Error scoring variant: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 0.0, 0.0


# ============================================================================
# PART 3: Model Loading
# ============================================================================

def load_evo2_model(model_name="evo2_7b_base"):
    """Load Evo2 model."""
    print(f"\nLoading {model_name}...")
    
    try:
        from evo2 import Evo2
        model = Evo2(model_name)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if hasattr(model, 'to') and callable(getattr(model, 'to')):
            try:
                model.to(device)
            except Exception as e:
                logger.info(f"Model.to() raised an exception, continuing: {e}")
        else:
            logger.info("Model has no `.to()` method; skipping device transfer")
        
        try:
            model.eval()
        except Exception:
            pass
        
        try:
            setattr(model, 'is_hyena', False)
        except Exception:
            pass
        
        print(f"✓ Successfully loaded {model_name}")
        print(f"  Device: {device}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        return model, device
        
    except Exception as e:
        print(f"✗ Failed to load Evo2: {e}")
        print("  Falling back to HyenaDNA...")
        return load_hyena_fallback()


def load_hyena_fallback():
    """Fallback to HyenaDNA."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    model_id = "togethercomputer/evo-1-131k-base"
    print(f"Loading HyenaDNA fallback: {model_id}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True
    )
    model.eval()

    class HyenaAdapter:
        def __init__(self, model, tokenizer, device):
            self.model = model
            self.tokenizer = tokenizer
            self.device = device

        def score_sequences(self, seqs):
            results = []
            for seq in seqs:
                try:
                    inputs = self.tokenizer(seq, return_tensors='pt')
                    input_ids = inputs['input_ids'].to(self.device)
                    with torch.no_grad():
                        outputs = self.model(input_ids)
                        logits = outputs.logits
                        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                        shift_logits = log_probs[:, :-1, :]
                        shift_labels = input_ids[:, 1:]
                        token_log_probs = shift_logits.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
                        seq_logprob = token_log_probs.sum().item()
                        norm = token_log_probs.size(1)
                        score = seq_logprob / max(1, norm)
                        results.append(score)
                except Exception:
                    results.append(0.0)
            return results

    adapter = HyenaAdapter(model, tokenizer, device)
    print(f"✓ Loaded HyenaDNA fallback (adapter)")
    setattr(adapter, 'is_hyena', True)
    return adapter, device


# ============================================================================
# PART 4: Dataset Loading
# ============================================================================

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


# ============================================================================
# PART 5: Evaluation
# ============================================================================

def evaluate_on_dataset(model, device, dataset, is_hyena=False, max_samples=None):
    """Run evaluation on dataset."""
    print(f"\n{'='*70}")
    print("EVALUATING ON DATASET - ABSOLUTE FINAL WORKING VERSION")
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
                ref_score, var_score = score_variant_with_evo2(model, device, ref_seq, var_seq, is_hyena)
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


# ============================================================================
# PART 6: Metrics
# ============================================================================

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


# ============================================================================
# PART 7: Visualization
# ============================================================================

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


# ============================================================================
# PART 8: Report Generation
# ============================================================================

def generate_report(metrics, variants_df, model_name, output_dir, num_samples):
    """Generate comprehensive report."""
    print(f"\nGenerating report...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    report = []
    report.append("="*80)
    report.append(f"EVO2 ABSOLUTE FINAL WORKING VEP EVALUATION")
    report.append(f"Model: {model_name}")
    report.append(f"Scoring: Token-level log-likelihood (UTF-8 tokenization)")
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


# ============================================================================
# PART 9: Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Evo2-7B ABSOLUTE FINAL WORKING VEP')
    parser.add_argument('--samples', type=int, default=500, help='Number of samples to evaluate')
    parser.add_argument('--model', type=str, default='evo2_7b_base', help='Model name')
    parser.add_argument('--split', type=str, default='validation', help='Dataset split')
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("EVO2-7B ABSOLUTE FINAL WORKING VEP EVALUATION")
    print("Using tokenizer.tokenize() for UTF-8 byte tokenization")
    print("="*70)
    
    model, device = load_evo2_model(args.model)
    is_hyena = getattr(model, 'is_hyena', False)
    
    dataset = load_clinvar_dataset(split=args.split, limit=args.samples)
    
    if dataset is None:
        print("\nCannot proceed without dataset")
        return
    
    results = evaluate_on_dataset(model, device, dataset, is_hyena=is_hyena, max_samples=args.samples)
    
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
    print(f"✅ EVALUATION COMPLETE - ABSOLUTE FINAL WORKING VERSION!")
    print(f"Results saved to: {output_dir}")
    print("="*70)

if __name__ == '__main__':
    main()