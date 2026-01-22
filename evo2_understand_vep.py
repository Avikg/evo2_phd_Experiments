from datasets import load_dataset

# Load the dataset
dataset = load_dataset(
    'GenerTeam/variant-effect-prediction',
    'ClinVar_VEP_results',
    split='test',
)

# Look at ONE variant
variant = dataset[0]

print("=" * 60)
print("WHAT'S IN THE DATASET:")
print("=" * 60)

for key, value in variant.items():
    print(f"{key:20s} = {value}")

print("\n" + "=" * 60)
print("DO YOU SEE ANY DNA SEQUENCE?")
print("=" * 60)
print(f"Is there a 'sequence' field? {'sequence' in variant}")
print(f"Is there a 'dna' field? {'dna' in variant}")
print(f"Is there a 'genomic_sequence' field? {'genomic_sequence' in variant}")

print("\n" + "=" * 60)
print("WHAT YOUR MODEL NEEDS:")
print("=" * 60)
print("Your model needs: ATCGATCGATCG[A]TCGATCG... (long DNA sequence)")
print("Dataset only has: chromosome number and position")
print("\nThat's why you need hg38 to FETCH the actual DNA sequence!")