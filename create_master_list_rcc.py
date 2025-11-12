import pandas as pd
import os

# Read the clinical sample file
clinical_sample = pd.read_csv('msk_met_2021/data_clinical_sample.txt', sep='\t', comment='#')

print(f"Total samples in dataset: {len(clinical_sample)}")
print(f"Unique cancer types: {clinical_sample['CANCER_TYPE'].unique()[:10]}")  # Show first 10

# Filter for RCC only - check what the cancer type column is called
# Try different possible column names
if 'CANCER_TYPE' in clinical_sample.columns:
    rcc_samples = clinical_sample[
        clinical_sample['CANCER_TYPE'].str.contains('Renal|Kidney|RCC', case=False, na=False)
    ].copy()
elif 'CANCER_TYPE_DETAILED' in clinical_sample.columns:
    rcc_samples = clinical_sample[
        clinical_sample['CANCER_TYPE_DETAILED'].str.contains('Renal|Kidney|RCC', case=False, na=False)
    ].copy()
else:
    print("Available columns:", clinical_sample.columns.tolist())
    rcc_samples = clinical_sample  # fallback

print(f"\nRCC samples found: {len(rcc_samples)}")
print(f"Unique RCC patients: {rcc_samples['PATIENT_ID'].nunique()}")

# Create master list
master_list = rcc_samples[['SAMPLE_ID', 'PATIENT_ID']].copy()
master_list.columns = ['Sample ID', 'Patient ID']

# Create output directory
os.makedirs('master_patient_lists', exist_ok=True)

# Save
master_list.to_csv('master_patient_lists/master_patient_list_rcc.tsv', sep='\t', index=False)

print(f"\n✓ Created RCC master patient list with {len(master_list)} samples")
print(f"✓ Unique RCC patients: {master_list['Patient ID'].nunique()}")