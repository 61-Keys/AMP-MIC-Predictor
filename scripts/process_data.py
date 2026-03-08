"""
AMP MIC Prediction - Phase 1: Data Processing Pipeline
=======================================================
Processes AMPGen data into a clean multi-pathogen dataset for training.

Inputs:
  - combined_database_filtered_v2(1).xlsx  (multi-pathogen MIC data)
  - regression_ecoli_all.csv               (E. coli logMIC regression data)
  - regression_stpa_all.csv                (S. aureus logMIC regression data)

Output:
  - amp_dataset_v1.csv  (clean, ML-ready dataset)
"""

import csv
import ast
import json
import openpyxl
import statistics
from collections import Counter, defaultdict

# ============================================================
# Step 1: Parse the combined multi-pathogen database
# ============================================================

print("=" * 60)
print("STEP 1: Parsing combined multi-pathogen database")
print("=" * 60)

wb = openpyxl.load_workbook(
    '/mnt/user-data/uploads/1772953125465_combined_database_filtered_v2_1_.xlsx',
    read_only=True
)
ws = wb.active

# Parse all entries
multi_pathogen_records = []
parse_errors = 0

for row in ws.iter_rows(min_row=2, values_only=True):
    seq, data_str = row
    seq = str(seq).strip()
    try:
        entries = ast.literal_eval(data_str)
        for e in entries:
            multi_pathogen_records.append({
                'sequence': seq,
                'pathogen': e['Corrected Target'],
                'logMIC': float(e['MIC Value']),
                'gram': e['P/N']
            })
    except Exception as ex:
        parse_errors += 1

print(f"Parsed {len(multi_pathogen_records)} peptide-pathogen pairs")
print(f"Parse errors: {parse_errors}")

# ============================================================
# Step 2: Parse E. coli and S. aureus regression datasets
# ============================================================

print("\n" + "=" * 60)
print("STEP 2: Parsing E. coli and S. aureus regression datasets")
print("=" * 60)

def parse_regression_csv(path, pathogen_name, gram_label):
    records = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for r in reader:
            seq = r['Sequence'].strip()
            try:
                logmic = float(r['logMIC'])
                records.append({
                    'sequence': seq,
                    'pathogen': pathogen_name,
                    'logMIC': logmic,
                    'gram': gram_label
                })
            except:
                pass
    return records

ecoli_records = parse_regression_csv(
    '/mnt/user-data/uploads/1772953125466_regression_ecoli_all.csv',
    'Escherichia coli', 'G-neg'
)
saureus_records = parse_regression_csv(
    '/mnt/user-data/uploads/1772953125466_regression_stpa_all.csv',
    'Staphylococcus aureus', 'G-pos'
)

print(f"E. coli records: {len(ecoli_records)}")
print(f"S. aureus records: {len(saureus_records)}")

# ============================================================
# Step 3: Merge all data sources, deduplicate
# ============================================================

print("\n" + "=" * 60)
print("STEP 3: Merging and deduplicating")
print("=" * 60)

# Combine all records
all_records = multi_pathogen_records + ecoli_records + saureus_records
print(f"Total records before dedup: {len(all_records)}")

# Group by (sequence, pathogen) and take median logMIC
grouped = defaultdict(list)
for r in all_records:
    key = (r['sequence'], r['pathogen'])
    grouped[key].append(r)

deduped = []
for (seq, pathogen), records in grouped.items():
    logmics = [r['logMIC'] for r in records]
    median_logmic = statistics.median(logmics)
    gram = records[0]['gram']
    deduped.append({
        'sequence': seq,
        'pathogen': pathogen,
        'logMIC': median_logmic,
        'gram': gram,
        'n_measurements': len(logmics)
    })

print(f"After dedup (median per seq-pathogen pair): {len(deduped)}")

# ============================================================
# Step 4: Filter for quality
# ============================================================

print("\n" + "=" * 60)
print("STEP 4: Filtering for quality")
print("=" * 60)

standard_aa = set('ACDEFGHIKLMNPQRSTVWY')

filtered = []
removed_reasons = Counter()

for r in deduped:
    seq = r['sequence']
    
    # Remove sequences with non-standard amino acids
    if any(c not in standard_aa for c in seq):
        removed_reasons['non_standard_aa'] += 1
        continue
    
    # Remove sequences too short (<5) or too long (>100)
    if len(seq) < 5:
        removed_reasons['too_short'] += 1
        continue
    if len(seq) > 100:
        removed_reasons['too_long'] += 1
        continue
    
    # Remove logMIC outside reasonable range
    if r['logMIC'] < -3 or r['logMIC'] > 5:
        removed_reasons['logMIC_out_of_range'] += 1
        continue
    
    filtered.append(r)

print(f"After filtering: {len(filtered)}")
print(f"Removed reasons: {dict(removed_reasons)}")

# ============================================================
# Step 5: Select top pathogens with enough data
# ============================================================

print("\n" + "=" * 60)
print("STEP 5: Selecting pathogens with sufficient data")
print("=" * 60)

pathogen_counts = Counter(r['pathogen'] for r in filtered)
MIN_ENTRIES = 100

selected_pathogens = {p for p, c in pathogen_counts.items() if c >= MIN_ENTRIES}

print(f"Pathogens with >= {MIN_ENTRIES} entries:")
for p, c in pathogen_counts.most_common():
    if c >= MIN_ENTRIES:
        gram = [r['gram'] for r in filtered if r['pathogen'] == p][0]
        active = sum(1 for r in filtered if r['pathogen'] == p and r['logMIC'] < 2.5)
        total = c
        print(f"  {c:6d}  ({gram:5s})  active={active:5d} ({100*active/total:.0f}%)  {p}")

final = [r for r in filtered if r['pathogen'] in selected_pathogens]
print(f"\nFinal dataset size: {len(final)}")

# ============================================================
# Step 6: Add derived columns
# ============================================================

print("\n" + "=" * 60)
print("STEP 6: Adding derived columns")
print("=" * 60)

for r in final:
    # Binary active/inactive (logMIC < 2.5 ≈ MIC < ~316 µM ≈ ~32 µg/mL for typical peptide)
    r['active'] = 1 if r['logMIC'] < 2.5 else 0
    
    # Sequence length
    r['seq_length'] = len(r['sequence'])
    
    # Gram type as binary
    r['gram_negative'] = 1 if r['gram'] == 'G-neg' else 0

# Stats
total_active = sum(r['active'] for r in final)
print(f"Active (logMIC < 2.5): {total_active} ({100*total_active/len(final):.1f}%)")
print(f"Inactive: {len(final) - total_active} ({100*(len(final)-total_active)/len(final):.1f}%)")

# Unique sequences
unique_seqs = len(set(r['sequence'] for r in final))
unique_pathogens = len(set(r['pathogen'] for r in final))
print(f"Unique sequences: {unique_seqs}")
print(f"Unique pathogens: {unique_pathogens}")

# ============================================================
# Step 7: Write the final dataset
# ============================================================

print("\n" + "=" * 60)
print("STEP 7: Writing final dataset")
print("=" * 60)

output_path = '/home/claude/amp_dataset_v1.csv'
fieldnames = ['sequence', 'pathogen', 'gram', 'gram_negative', 'logMIC', 'active', 'seq_length', 'n_measurements']

with open(output_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    # Sort by pathogen, then sequence for reproducibility
    for r in sorted(final, key=lambda x: (x['pathogen'], x['sequence'])):
        writer.writerow({k: r[k] for k in fieldnames})

print(f"Written to: {output_path}")
print(f"Total rows: {len(final)}")

# Final summary
print("\n" + "=" * 60)
print("FINAL DATASET SUMMARY")
print("=" * 60)
print(f"{'Pathogen':<30s} {'Gram':>5s} {'Total':>6s} {'Active':>7s} {'Inactive':>9s} {'%Active':>8s}")
print("-" * 75)
for pathogen in sorted(selected_pathogens):
    subset = [r for r in final if r['pathogen'] == pathogen]
    active = sum(r['active'] for r in subset)
    gram = subset[0]['gram']
    print(f"{pathogen:<30s} {gram:>5s} {len(subset):>6d} {active:>7d} {len(subset)-active:>9d} {100*active/len(subset):>7.1f}%")
