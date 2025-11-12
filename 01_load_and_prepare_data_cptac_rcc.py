# 01_load_and_prepare_data_cptac_rcc.py
#
# DESCRIPTION:
# This script loads and prepares the clinical and genomic data for the CPTAC RCC cohort.
# Adapted specifically for CPTAC data format (not MSK-MET/GENIE).
#
# USAGE:
# python 01_load_and_prepare_data_cptac_rcc.py
# (Run from the project root directory)

import pandas as pd
import numpy as np
import os

def main():
    """Main function to run the CPTAC RCC data preparation pipeline."""
    
    # --- 1. SETUP ---
    print("=" * 80)
    print("CPTAC RCC Data Processing Pipeline")
    print("=" * 80)
    print("\n--- Step 1: Initializing setup ---")
    
    # Paths (adjusted for CPTAC structure)
    PATH_CLINICAL = "msk_met_2021"  # Contains CPTAC clinical files
    PATH_GENOMIC = "genie_public"   # Contains CPTAC genomic files
    PATH_OUTPUT = "analysis_data_rcc"
    PATH_GENE_LIST = "oncokb/unique_genes/unique_genes_rcc.txt"
    
    # Create output directory if it doesn't exist
    if not os.path.exists(PATH_OUTPUT):
        os.makedirs(PATH_OUTPUT)
        print(f"✓ Created output directory: {PATH_OUTPUT}")
    else:
        print(f"✓ Output directory exists: {PATH_OUTPUT}")

    # Load the RCC gene list
    try:
        with open(PATH_GENE_LIST, 'r') as f:
            rcc_genes = [line.strip() for line in f if line.strip()]
        print(f"✓ Loaded {len(rcc_genes)} RCC genes from gene list")
        print(f"  Genes: {', '.join(rcc_genes[:5])}...")
    except FileNotFoundError:
        print(f"✗ Error: Gene list file not found at {PATH_GENE_LIST}")
        print("  Creating default RCC gene list...")
        rcc_genes = ['VHL', 'PBRM1', 'SETD2', 'BAP1', 'KDM5C', 'PTEN', 'TP53', 'MTOR', 'TSC1', 'TSC2']
        print(f"  Using default genes: {', '.join(rcc_genes)}")

    # --- 2. LOAD CLINICAL DATA ---
    print("\n--- Step 2: Loading CPTAC clinical data ---")
    
    try:
        # Load patient-level clinical data
        patient_file = os.path.join(PATH_CLINICAL, "data_clinical_patient.txt")
        clinical_patient = pd.read_csv(patient_file, sep='\t', comment='#')
        print(f"✓ Loaded patient clinical data: {clinical_patient.shape[0]} patients")
        
        # Load sample-level clinical data
        sample_file = os.path.join(PATH_CLINICAL, "data_clinical_sample.txt")
        clinical_sample = pd.read_csv(sample_file, sep='\t', comment='#')
        print(f"✓ Loaded sample clinical data: {clinical_sample.shape[0]} samples")
        
        # Display available columns
        print(f"\nPatient data columns: {list(clinical_patient.columns[:10])}...")
        print(f"Sample data columns: {list(clinical_sample.columns[:10])}...")
        
    except FileNotFoundError as e:
        print(f"✗ Error loading clinical data: {e}")
        print("  Please ensure data_clinical_patient.txt and data_clinical_sample.txt exist")
        return
    except Exception as e:
        print(f"✗ Error reading clinical files: {e}")
        return

    # --- 3. PROCESS CLINICAL FEATURES ---
    print("\n--- Step 3: Processing clinical features ---")
    
    # Merge patient and sample data
    clinical_data = pd.merge(
        clinical_patient, 
        clinical_sample, 
        on='PATIENT_ID', 
        how='left',
        suffixes=('', '_sample')
    )
    print(f"✓ Merged clinical data: {clinical_data.shape[0]} records")
    
    # Check for common clinical features
    feature_checks = {
        'Age': ['AGE', 'AGE_AT_DIAGNOSIS', 'AGE_AT_SEQ_REPORT'],
        'Sex': ['SEX', 'GENDER'],
        'Cancer Type': ['CANCER_TYPE', 'CANCER_TYPE_DETAILED'],
        'Sample Type': ['SAMPLE_TYPE', 'SAMPLE_CLASS'],
        'Stage': ['STAGE', 'TUMOR_STAGE', 'AJCC_STAGE']
    }
    
    print("\nAvailable clinical features:")
    for feature_name, possible_cols in feature_checks.items():
        found_cols = [col for col in possible_cols if col in clinical_data.columns]
        if found_cols:
            print(f"  ✓ {feature_name}: {found_cols[0]}")
        else:
            print(f"  ✗ {feature_name}: Not found")
    
    # --- 4. LOAD GENOMIC DATA ---
    print("\n--- Step 4: Loading genomic data ---")
    
    # Load mutation data
    try:
        mutations_file = os.path.join(PATH_GENOMIC, "data_mutations_extended.txt")
        if os.path.exists(mutations_file):
            print(f"Loading mutations from: {mutations_file}")
            mutations = pd.read_csv(mutations_file, sep='\t', comment='#', low_memory=False)
            print(f"✓ Loaded mutation data: {mutations.shape[0]} mutations")
            print(f"  Unique samples: {mutations['Tumor_Sample_Barcode'].nunique()}")
            print(f"  Unique genes: {mutations['Hugo_Symbol'].nunique()}")
        else:
            # Try alternate name
            mutations_file = os.path.join(PATH_GENOMIC, "data_mutations.txt")
            mutations = pd.read_csv(mutations_file, sep='\t', comment='#', low_memory=False)
            print(f"✓ Loaded mutation data: {mutations.shape[0]} mutations")
    except FileNotFoundError:
        print("✗ Warning: Mutation data not found")
        mutations = pd.DataFrame()
    except Exception as e:
        print(f"✗ Error loading mutations: {e}")
        mutations = pd.DataFrame()
    
    # Load CNA data
    try:
        cna_file = os.path.join(PATH_GENOMIC, "data_CNA.txt")
        if os.path.exists(cna_file):
            cna_data = pd.read_csv(cna_file, sep='\t', comment='#')
            print(f"✓ Loaded CNA data: {cna_data.shape[0]} genes x {cna_data.shape[1]-1} samples")
        else:
            # Try alternate name
            cna_file = os.path.join(PATH_GENOMIC, "data_cna.txt")
            cna_data = pd.read_csv(cna_file, sep='\t', comment='#')
            print(f"✓ Loaded CNA data: {cna_data.shape[0]} genes x {cna_data.shape[1]-1} samples")
    except FileNotFoundError:
        print("✗ Warning: CNA data not found")
        cna_data = pd.DataFrame()
    except Exception as e:
        print(f"✗ Error loading CNA: {e}")
        cna_data = pd.DataFrame()

    # --- 5. CREATE SAMPLE TO PATIENT MAPPING ---
    print("\n--- Step 5: Creating sample-to-patient mapping ---")
    
    # Create mapping from sample ID to patient ID
    if 'SAMPLE_ID' in clinical_sample.columns and 'PATIENT_ID' in clinical_sample.columns:
        sample_to_patient = dict(zip(clinical_sample['SAMPLE_ID'], clinical_sample['PATIENT_ID']))
        print(f"✓ Created mapping for {len(sample_to_patient)} samples")
    else:
        print("✗ Warning: Cannot create sample-to-patient mapping")
        sample_to_patient = {}

    # --- 6. CREATE BINARY ALTERATION MATRIX ---
    print("\n--- Step 6: Creating binary alteration matrix ---")
    
    # Get all unique patients
    all_patients = clinical_patient['PATIENT_ID'].unique()
    print(f"Processing {len(all_patients)} patients")
    
    # Initialize genomic matrix
    genomic_features = {}
    
    # Process mutations
    if not mutations.empty and len(sample_to_patient) > 0:
        print("\nProcessing mutations...")
        
        # Add patient ID to mutations
        mutations['PATIENT_ID'] = mutations['Tumor_Sample_Barcode'].map(sample_to_patient)
        mutations_with_patients = mutations.dropna(subset=['PATIENT_ID'])
        
        print(f"  Mapped {len(mutations_with_patients)} mutations to patients")
        
        # Filter for genes of interest
        genes_in_mutations = set(mutations_with_patients['Hugo_Symbol'].unique())
        target_genes = set(rcc_genes) & genes_in_mutations
        
        if target_genes:
            mutations_filtered = mutations_with_patients[
                mutations_with_patients['Hugo_Symbol'].isin(target_genes)
            ]
            
            # Create mutation matrix
            for gene in target_genes:
                gene_muts = mutations_filtered[mutations_filtered['Hugo_Symbol'] == gene]
                patients_with_mut = set(gene_muts['PATIENT_ID'].unique())
                genomic_features[f'{gene}_mut'] = [1 if p in patients_with_mut else 0 for p in all_patients]
            
            print(f"  ✓ Created mutation features for {len(target_genes)} genes")
    else:
        print("  ✗ Skipping mutations (no data or mapping)")
    
    # Process CNAs
    if not cna_data.empty and len(sample_to_patient) > 0:
        print("\nProcessing copy number alterations...")
        
        # Find the gene column (CPTAC might use different names)
        gene_col = None
        for possible_col in ['Hugo_Symbol', 'gene', 'Gene', 'gene_name', 'GENE']:
            if possible_col in cna_data.columns:
                gene_col = possible_col
                break
        
        if gene_col is None:
            print(f"  ✗ Cannot find gene column in CNA data")
            print(f"  Available columns: {list(cna_data.columns[:5])}...")
            target_genes_cna = set()
        else:
            print(f"  Using gene column: {gene_col}")
            # Filter for genes of interest
            genes_in_cna = set(cna_data[gene_col].unique())
            target_genes_cna = set(rcc_genes) & genes_in_cna
        
        # Get sample columns (exclude gene column and Entrez_Gene_Id)
        sample_cols = [col for col in cna_data.columns if col not in [gene_col, 'Entrez_Gene_Id', 'Entrez_Gene_ID', 'entrez_id']]
        
        if target_genes_cna:
            cna_filtered = cna_data[cna_data[gene_col].isin(target_genes_cna)]
            
            for gene in target_genes_cna:
                gene_cna = cna_filtered[cna_filtered[gene_col] == gene]
                
                if len(gene_cna) > 0:
                    # Amplifications (CNA >= 2)
                    amp_samples = []
                    del_samples = []
                    
                    for col in sample_cols:
                        if col in gene_cna.columns:
                            val = gene_cna[col].values[0]
                            if pd.notna(val):
                                if val >= 2:
                                    amp_samples.append(col)
                                elif val <= -2:
                                    del_samples.append(col)
                    
                    # Map samples to patients
                    amp_patients = set([sample_to_patient.get(s) for s in amp_samples if sample_to_patient.get(s)])
                    del_patients = set([sample_to_patient.get(s) for s in del_samples if sample_to_patient.get(s)])
                    
                    genomic_features[f'{gene}_amp'] = [1 if p in amp_patients else 0 for p in all_patients]
                    genomic_features[f'{gene}_del'] = [1 if p in del_patients else 0 for p in all_patients]
            
            print(f"  ✓ Created CNA features for {len(target_genes_cna)} genes")
    else:
        print("  ✗ Skipping CNAs (no data or mapping)")
    
    # Create genomic dataframe
    if genomic_features:
        genomic_df = pd.DataFrame(genomic_features, index=all_patients)
        genomic_df.index.name = 'PATIENT_ID'
        genomic_df = genomic_df.reset_index()
        print(f"\n✓ Created genomic matrix: {genomic_df.shape[0]} patients x {genomic_df.shape[1]-1} features")
    else:
        print("\n✗ Warning: No genomic features created")
        genomic_df = pd.DataFrame({'PATIENT_ID': all_patients})

    # --- 7. MERGE AND SAVE ---
    print("\n--- Step 7: Merging data and saving output ---")
    
    # Use one row per patient (take first sample if multiple)
    clinical_per_patient = clinical_data.groupby('PATIENT_ID').first().reset_index()
    
    # Merge clinical and genomic
    final_data = pd.merge(clinical_per_patient, genomic_df, on='PATIENT_ID', how='left')
    
    # Fill missing genomic data with 0
    genomic_cols = [col for col in final_data.columns if col.endswith(('_mut', '_amp', '_del'))]
    final_data[genomic_cols] = final_data[genomic_cols].fillna(0).astype(int)
    
    # Save output
    output_file = os.path.join(PATH_OUTPUT, "cptac_rcc_clinical_genomic_data.csv")
    final_data.to_csv(output_file, index=False)
    
    print(f"\n✓ Final dataset saved to: {output_file}")
    print(f"  Shape: {final_data.shape[0]} patients x {final_data.shape[1]} features")
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total patients: {len(all_patients)}")
    print(f"Clinical features: {len([c for c in final_data.columns if not c.endswith(('_mut', '_amp', '_del'))])}")
    print(f"Genomic features: {len(genomic_cols)}")
    
    if genomic_cols:
        print(f"\nGenomic alteration summary:")
        for col in sorted(genomic_cols):
            count = final_data[col].sum()
            pct = (count / len(final_data)) * 100
            print(f"  {col}: {count} patients ({pct:.1f}%)")
    
    print("\n✓ Pipeline completed successfully!")
    print("=" * 80)

if __name__ == '__main__':
    main()