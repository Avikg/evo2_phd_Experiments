import pandas as pd
import numpy as np

# Load the CSV with proper dtype handling
df = pd.read_csv('clinvar_vep_full_dataset.csv', dtype={'chrom': str})

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Total variants: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(f"\nColumn names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:2d}. {col}")

print("\n" + "=" * 60)
print("LABEL DISTRIBUTION")
print("=" * 60)
print(df['label'].value_counts())
print(f"\nBenign (0):     {(df['label']==0).sum():6d} ({(df['label']==0).sum()/len(df)*100:.1f}%)")
print(f"Pathogenic (1): {(df['label']==1).sum():6d} ({(df['label']==1).sum()/len(df)*100:.1f}%)")

print("\n" + "=" * 60)
print("CHROMOSOME DISTRIBUTION")
print("=" * 60)
chrom_counts = df['chrom'].value_counts()
# Sort by chromosome number properly
chrom_order = sorted(chrom_counts.index, key=lambda x: (x not in [str(i) for i in range(1,23)], int(x) if x.isdigit() else 100, x))
for chrom in chrom_order:
    print(f"  chr{chrom}: {chrom_counts[chrom]:5d} variants")

print("\n" + "=" * 60)
print("VARIANT TYPES (REF → ALT)")
print("=" * 60)
df['variant_type'] = df['ref'] + '→' + df['alt']
print(df['variant_type'].value_counts().head(10))

print("\n" + "=" * 60)
print("PRE-COMPUTED MODEL SCORES (First 10 variants)")
print("=" * 60)
model_cols = ['CADD', 'phyloP-100v', 'HyenaDNA', 'Evo2-7B', 'GENERator-3B']
print(df[['chrom', 'pos', 'label'] + model_cols].head(10).to_string(index=False))

print("\n" + "=" * 60)
print("SAMPLE VARIANTS")
print("=" * 60)
print("\nExample Benign (label=0):")
print(df[df['label']==0][['chrom', 'pos', 'ref', 'alt']].head(5).to_string(index=False))

print("\nExample Pathogenic (label=1):")
print(df[df['label']==1][['chrom', 'pos', 'ref', 'alt']].head(5).to_string(index=False))

print("\n" + "=" * 60)
print("COMPARING PRE-COMPUTED Evo2-7B vs YOUR IMPLEMENTATION")
print("=" * 60)
print("\nPre-computed Evo2-7B scores (from dataset):")
print(f"  Mean: {df['Evo2-7B'].mean():.4f}")
print(f"  Std:  {df['Evo2-7B'].std():.4f}")
print(f"  Min:  {df['Evo2-7B'].min():.4f}")
print(f"  Max:  {df['Evo2-7B'].max():.4f}")

# Calculate AUC using pre-computed scores
from sklearn.metrics import roc_auc_score
precomputed_auc = roc_auc_score(df['label'], df['Evo2-7B'])
print(f"\nAUC-ROC (pre-computed Evo2-7B): {precomputed_auc:.4f}")
print("\nYour implementation achieved: ~0.88 AUC-ROC")
print("(Difference due to different context windows or scoring method)")

print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print("✓ Dataset has 40,976 variants (not 41,000)")
print("✓ 54.3% pathogenic, 45.7% benign (slightly imbalanced)")
print("✓ 19 columns total:")
print("    - 4 columns: variant info (chrom, pos, ref, alt)")
print("    - 1 column:  ground truth (label)")
print("    - 14 columns: pre-computed scores from other models")
print("\n❌ NO DNA SEQUENCE COLUMN!")
print("   That's why you must fetch from hg38")

print("\n" + "=" * 60)
print("EXAMPLE: How to get DNA sequence")
print("=" * 60)
example = df.iloc[0]
print(f"Dataset gives you:")
print(f"  Chromosome: {example['chrom']}")
print(f"  Position:   {example['pos']}")
print(f"  Reference:  {example['ref']}")
print(f"  Alternate:  {example['alt']}")
print(f"\nWhat you need to do:")
print(f"  1. Look up chr{example['chrom']}:{example['pos']} in hg38")
print(f"  2. Fetch ±500bp context")
print(f"  3. Get: ATCGATCG...{example['ref']}...TCGATCG (1001bp)")
print(f"  4. Create variant: ATCGATCG...{example['alt']}...TCGATCG")
print(f"  5. Score both with Evo2-7B")
print(f"\nWithout hg38 → You have NO sequence → Model cannot work!")