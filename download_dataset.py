from datasets import load_dataset
import pandas as pd

print("Downloading ClinVar dataset...")
dataset = load_dataset(
    'GenerTeam/variant-effect-prediction',
    'ClinVar_VEP_results',
    split='test',
)

print(f"Total variants: {len(dataset)}")

# Convert to pandas DataFrame
print("Converting to DataFrame...")
df = pd.DataFrame(dataset)

# Save to CSV
output_file = 'clinvar_vep_full_dataset.csv'
print(f"Saving to {output_file}...")
df.to_csv(output_file, index=False)

print(f"✅ Done! Saved {len(df)} variants to {output_file}")

# Show first few rows
print("\nFirst 5 rows:")
print(df.head())

# Show column info
print("\nDataset columns:")
print(df.columns.tolist())

# Show summary statistics
print("\nDataset summary:")
print(f"Total variants: {len(df)}")
print(f"Benign (label=0): {(df['label']==0).sum()}")
print(f"Pathogenic (label=1): {(df['label']==1).sum()}")
print(f"Chromosomes: {sorted(df['chrom'].unique())}")