import pyfaidx

# Load hg38 genome
genome = pyfaidx.Fasta('/home/avik/.cache/evo2_vep/hg38.fa')

# The dataset told us: chromosome 1, position 69511
chrom = 'chr1'
pos = 69511

# Fetch 500 bases BEFORE and AFTER from hg38
start = pos - 500
end = pos + 500

sequence = str(genome[chrom][start:end]).upper()

print("=" * 60)
print("WHAT hg38 GIVES YOU:")
print("=" * 60)
print(f"Dataset said: chr{chrom}:{pos}")
print(f"hg38 fetched: {len(sequence)} letters of DNA")
print(f"\nFirst 100 letters:")
print(sequence[:100])
print(f"\nPosition {pos} (middle):")
print(sequence[495:505])  # Around the variant position
print(f"\nLast 100 letters:")
print(sequence[-100:])

print("\n" + "=" * 60)
print("THIS IS WHAT YOUR MODEL USES!")
print("=" * 60)
print(f"Total DNA sequence length: {len(sequence)} base pairs")
print("Without hg38, you would have NOTHING to give the model!")