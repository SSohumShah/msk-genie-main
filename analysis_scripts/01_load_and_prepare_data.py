# 01_load_and_prepare_data.py
#
# DESCRIPTION:
# This script loads and prepares the clinical and genomic data for the bladder cancer cohort.
# It replicates the initial data processing steps from the reference paper for bladder cancer.
# This version includes processing for specific metastatic sites to enable detailed survival analysis.
#
# USAGE:
# python analysis_scripts/01_load_and_prepare_data.py
# (Run from the project root directory)

import pandas as pd
import numpy as np
import os

def main():
    """Main function to run the data preparation pipeline."""
    
    # --- 1. SETUP ---
    print("--- Step 1: Initializing setup ---")
    
    # Paths are relative to the project root directory
    PATH_MSK_MET = "msk_met_2021"
    PATH_GENIE = "genie_public"
    PATH_OUTPUT = "analysis_data_rcc"
    PATH_GENE_LIST = "oncokb/unique_genes/unique_genes_rcc.txt"
    PATH_MASTER_PATIENT_LIST = "master_patient_lists/master_patient_list_rcc.tsv"

    # Create output directory if it doesn't exist
    if not os.path.exists(PATH_OUTPUT):
        os.makedirs(PATH_OUTPUT)
        print(f"Created output directory: {PATH_OUTPUT}")

    # Load the master patient list
    try:
        master_patient_list = pd.read_csv(PATH_MASTER_PATIENT_LIST, sep='\t')
        print(f"Loaded master patient list with {len(master_patient_list)} entries.")
        
        # Master list already contains only bladder cancer patients, so use all entries
        bladder_samples = master_patient_list.copy()
        print(f"Using all {len(bladder_samples)} bladder cancer samples from master list.")
        
        # Extract unique sample IDs and patient IDs (MSK-MET format, not GENIE)
        genie_sample_ids = bladder_samples['Sample ID'].unique()
        genie_patient_ids = bladder_samples['Patient ID'].unique()
        
        # Create mapping from sample IDs to patient IDs for MSK-MET matching
        # For MSK-MET data, sample IDs map directly to patient IDs
        genie_to_msk_patient_map = {}
        for _, row in bladder_samples.iterrows():
            sample_id = row['Sample ID']
            patient_id = row['Patient ID']
            genie_to_msk_patient_map[sample_id] = patient_id
                
        print(f"Created mapping for {len(genie_to_msk_patient_map)} samples to MSK-MET patient IDs.")
        
    except FileNotFoundError:
        print(f"Error: Master patient list not found at {PATH_MASTER_PATIENT_LIST}")
        print("Please ensure the 'master_patient_list.tsv' file exists in the project root.")
        return

    # Load the list of unique genes for bladder cancer
    try:
        with open(PATH_GENE_LIST, 'r') as f:
            bladder_cancer_genes = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(bladder_cancer_genes)} bladder cancer genes.")
    except FileNotFoundError:
        print(f"Error: Gene list file not found at {PATH_GENE_LIST}")
        print("Please create a 'unique_genes.txt' file in the project root.")
        return

    # --- 2. LOAD AND PROCESS MSK-MET CLINICAL DATA ---
    print("\n--- Step 2: Loading and processing MSK-MET clinical data ---")
    
    try:
        clinical_patient_df = pd.read_csv(os.path.join(PATH_MSK_MET, "data_clinical_patient.txt"), sep='\t', comment='#')
        clinical_sample_df = pd.read_csv(os.path.join(PATH_MSK_MET, "data_clinical_sample.txt"), sep='\t', comment='#')
    except FileNotFoundError as e:
        print(f"Error loading clinical data: {e}")
        return

    # Filter for patients from the master list who are also in MSK-MET data
    msk_met_patient_ids = list(genie_to_msk_patient_map.values())
    bladder_patient_ids = [pid for pid in msk_met_patient_ids if pid in clinical_patient_df['PATIENT_ID'].values]
    print(f"Identified {len(bladder_patient_ids)} patients from master list found in MSK-MET data.")

    clinical_patient_bladder = clinical_patient_df[clinical_patient_df['PATIENT_ID'].isin(bladder_patient_ids)]
    clinical_sample_bladder = clinical_sample_df[clinical_sample_df['PATIENT_ID'].isin(bladder_patient_ids)]

    # --- 2.5. EXPORT PATIENT OVERLAP ANALYSIS ---
    print("\n--- Step 2.5: Analyzing patient overlap between GENIE and MSK-MET datasets ---")
    
    # Get all unique patient IDs from each dataset
    all_msk_met_patient_ids = set(msk_met_patient_ids)  # All patients mapped from GENIE to MSK-MET
    available_msk_met_patient_ids = set(clinical_patient_df['PATIENT_ID'].values)  # All patients actually in MSK-MET data
    
    # Find patients only in GENIE (mapped to MSK-MET IDs but not found in MSK-MET data)
    only_in_genie = all_msk_met_patient_ids - available_msk_met_patient_ids
    
    # Find patients only in MSK-MET (in MSK-MET data but not in our mapped GENIE list)
    only_in_msk_met = available_msk_met_patient_ids - all_msk_met_patient_ids
    
    # Find patients in both datasets
    in_both_datasets = all_msk_met_patient_ids & available_msk_met_patient_ids
    
    print(f"Patients mapped from GENIE but not found in MSK-MET: {len(only_in_genie)}")
    print(f"Patients in MSK-MET but not in GENIE mapping: {len(only_in_msk_met)}")
    print(f"Patients found in both datasets: {len(in_both_datasets)}")
    
    # Create comprehensive overlap dataframe
    overlap_data = []
    
    # Add patients only in GENIE
    for patient_id in only_in_genie:
        overlap_data.append({
            'PATIENT_ID': patient_id,
            'IN_GENIE': 1,
            'IN_MSK_MET': 0,
            'DATASET_STATUS': 'GENIE_ONLY'
        })
    
    # Add patients only in MSK-MET
    for patient_id in only_in_msk_met:
        overlap_data.append({
            'PATIENT_ID': patient_id,
            'IN_GENIE': 0,
            'IN_MSK_MET': 1,
            'DATASET_STATUS': 'MSK_MET_ONLY'
        })
    
    # Add patients in both datasets
    for patient_id in in_both_datasets:
        overlap_data.append({
            'PATIENT_ID': patient_id,
            'IN_GENIE': 1,
            'IN_MSK_MET': 1,
            'DATASET_STATUS': 'BOTH_DATASETS'
        })
    
    # Create and save overlap dataframe
    overlap_df = pd.DataFrame(overlap_data)
    overlap_output_file = os.path.join(PATH_OUTPUT, "patient_overlap_analysis_bladder.csv")
    overlap_df.to_csv(overlap_output_file, index=False)
    
    print(f"Patient overlap analysis saved to: {overlap_output_file}")
    print("Dataset status distribution:")
    print(overlap_df['DATASET_STATUS'].value_counts())
    
    # --- DIAGNOSTIC: FIND MISSING BLADDER CANCER PATIENT ---
    print("\n--- DIAGNOSTIC: Identifying missing bladder cancer patient ---")
    
    # Get all bladder cancer patients from MSK-MET (both subtypes)
    bladder_cancer_samples = clinical_sample_df[clinical_sample_df['CANCER_TYPE'] == 'Bladder Cancer']
    all_bladder_patients_msk = set(bladder_cancer_samples['PATIENT_ID'].unique())
    
    print(f"Total bladder cancer patients in MSK-MET: {len(all_bladder_patients_msk)}")
    print(f"Bladder cancer patients in our analysis: {len(in_both_datasets)}")
    
    # Find the missing patient(s)
    missing_patients = all_bladder_patients_msk - in_both_datasets
    print(f"Missing bladder cancer patient(s): {missing_patients}")
    
    if missing_patients:
        print("\nDetails of missing patient(s):")
        for patient_id in missing_patients:
            patient_samples = bladder_cancer_samples[bladder_cancer_samples['PATIENT_ID'] == patient_id]
            print(f"\nPatient ID: {patient_id}")
            print(f"  Number of samples: {len(patient_samples)}")
            print(f"  Sample IDs: {list(patient_samples['SAMPLE_ID'].values)}")
            print(f"  Cancer type detailed: {list(patient_samples['CANCER_TYPE_DETAILED'].unique())}")
            print(f"  Primary sites: {list(patient_samples['PRIMARY_SITE'].unique())}")
            
            # Check if any of these samples exist in GENIE
            sample_ids = list(patient_samples['SAMPLE_ID'].values)
            genie_matches = []
            for sample_id in sample_ids:
                # Check various GENIE naming patterns
                genie_patterns = [
                    f"GENIE-MSK-{sample_id}",
                    f"GENIE-MSK-{sample_id}-T01-IM3",
                    f"GENIE-MSK-{sample_id}-T01-IM5",
                    f"GENIE-MSK-{sample_id}-T01-IM6"
                ]
                for pattern in genie_patterns:
                    if pattern in genie_sample_ids:
                        genie_matches.append(pattern)
            
            print(f"  Potential GENIE matches: {genie_matches}")
            
            # Check if this patient exists in our GENIE mapping
            reverse_mapped = [sample for sample, pid in genie_to_msk_patient_map.items() if pid == patient_id]
            print(f"  Found in GENIE mapping: {reverse_mapped}")

    # --- 3. CALCULATE METASTATIC SITE COUNT (MSC) & TROPISM ---
    print("\n--- Step 3: Calculating Metastatic Site Count (MSC) and processing tropism ---")
    
    # Get the maximum MET_SITE_COUNT per patient
    msc_counts = clinical_sample_bladder.groupby('PATIENT_ID')['MET_SITE_COUNT'].max().reset_index()
    msc_counts.rename(columns={'MET_SITE_COUNT': 'MSC'}, inplace=True)
    
    clinical_data = pd.merge(clinical_patient_bladder, msc_counts, on='PATIENT_ID', how='left')
    clinical_data['MSC'] = clinical_data['MSC'].fillna(0).astype(int)

    # Create MSC groups based on the paper's categories
    conditions = [
        (clinical_data['MSC'] == 0),
        (clinical_data['MSC'].between(1, 2)),
        (clinical_data['MSC'].between(3, 4)),
        (clinical_data['MSC'] >= 5)
    ]
    choices = ['0 sites', '1-2 sites', '3-4 sites', '>=5 sites']
    clinical_data['MSC_GROUP'] = np.select(conditions, choices, default='Other')
    
    print("Metastatic Site Count (MSC) distribution:")
    print(clinical_data['MSC_GROUP'].value_counts())

    # Process all metastatic sites for tropism analysis
    print("\nProcessing metastatic tropism (all metastatic sites)...")
    met_sites = clinical_sample_bladder[['PATIENT_ID', 'METASTATIC_SITE']].dropna()
    all_sites = met_sites['METASTATIC_SITE'].unique()

    for site in all_sites:
        site_col_name = f"{site.replace(' ', '_').replace('/', '_')}_met"
        patients_with_site_met = met_sites[met_sites['METASTATIC_SITE'].str.contains(site, case=False)]['PATIENT_ID'].unique()
        clinical_data[site_col_name] = clinical_data['PATIENT_ID'].isin(patients_with_site_met).astype(int)
        print(f"Created flag for {site}: {clinical_data[site_col_name].sum()} patients.")

    # --- 4. LOAD AND PROCESS GENIE GENOMIC DATA ---
    print("\n--- Step 4: Loading and processing GENIE genomic data ---")
    
    # Use the pre-filtered sample IDs from the master patient list
    print(f"Using {len(genie_sample_ids)} bladder cancer samples from master patient list.")
    
    # Focus on primary tumor samples as per the paper's methodology
    primary_genie_sample_ids = [sid for sid in genie_sample_ids if 'T01' in sid or 'Primary' in sid]
    if not primary_genie_sample_ids:
        # If no explicit primary samples found, use all samples from master list
        primary_genie_sample_ids = genie_sample_ids
        print(f"No explicit primary samples found, using all {len(primary_genie_sample_ids)} samples from master list.")
    else:
        print(f"Found {len(primary_genie_sample_ids)} primary tumor samples from master list.")
    
    # Load genomic data from MSK-MET (not GENIE)
    mutations_df = pd.read_csv(os.path.join(PATH_MSK_MET, "data_mutations.txt"), sep='\t', comment='#', low_memory=False)
    cna_matrix = pd.read_csv(os.path.join(PATH_MSK_MET, "data_cna.txt"), sep='\t', comment='#')

    # Build union of genes: OncoKB list U all genes present in GENIE mutation and CNA files
    genes_oncokb = set(bladder_cancer_genes)
    genes_in_mutations = set(mutations_df['Hugo_Symbol'].dropna().unique())
    genes_in_cna = set(cna_matrix['Hugo_Symbol'].dropna().unique())
    union_gene_list = sorted(genes_oncokb | genes_in_mutations | genes_in_cna)
    print(f"Using union gene set with {len(union_gene_list)} genes (OncoKB ∪ GENIE mutations ∪ GENIE CNA).")

    # Filter mutations for the samples from master list and union gene set
    mutations_bladder = mutations_df[
        (mutations_df['Tumor_Sample_Barcode'].isin(primary_genie_sample_ids)) &
        (mutations_df['Hugo_Symbol'].isin(union_gene_list))
    ].copy()

    # Filter CNA matrix for union gene set and samples from master list
    cna_genes_filter = cna_matrix['Hugo_Symbol'].isin(union_gene_list)
    cna_bladder_genes = cna_matrix[cna_genes_filter]

    # Get column names that match sample IDs from master list
    sample_columns = [col for col in cna_bladder_genes.columns if col in primary_genie_sample_ids]
    cna_bladder_subset = cna_bladder_genes[['Hugo_Symbol'] + sample_columns]

    print(f"Found {len(sample_columns)} samples with CNA data from master list.")

    # --- 5. CREATE BINARY ALTERATION MATRIX ---
    print("\n--- Step 5: Creating binary alteration matrix ---")
    
    # Use the pre-computed mapping from setup
    print(f"Using pre-computed mapping for {len(genie_to_msk_patient_map)} GENIE samples to MSK-MET patients.")

    # Add patient ID column to mutations data
    mutations_bladder['PATIENT_ID'] = mutations_bladder['Tumor_Sample_Barcode'].map(genie_to_msk_patient_map)
    mutations_bladder = mutations_bladder.dropna(subset=['PATIENT_ID'])

    # Create base matrix with all patients
    all_patients = clinical_data[['PATIENT_ID']].copy().set_index('PATIENT_ID')

    # Create mutation pivot
    if len(mutations_bladder) > 0:
        mut_pivot = (mutations_bladder.pivot_table(index='PATIENT_ID', columns='Hugo_Symbol', values='Tumor_Sample_Barcode', aggfunc='count') > 0).astype(int)
        mut_pivot.columns = [f"{col}_mut" for col in mut_pivot.columns]
    else:
        mut_pivot = pd.DataFrame(index=all_patients.index)
    
    # Process CNA data from matrix format
    if len(sample_columns) > 0:
        cna_long = cna_bladder_subset.melt(id_vars='Hugo_Symbol', var_name='SAMPLE_ID', value_name='CNA_value')
        cna_long['PATIENT_ID'] = cna_long['SAMPLE_ID'].map(genie_to_msk_patient_map)
        cna_long = cna_long.dropna(subset=['PATIENT_ID', 'CNA_value'])
        
        # Amplifications (CNA value >= 2)
        amp_df = cna_long[cna_long['CNA_value'] >= 2]
        if len(amp_df) > 0:
            amp_pivot = (amp_df.pivot_table(index='PATIENT_ID', columns='Hugo_Symbol', values='CNA_value', aggfunc='count') > 0).astype(int)
            amp_pivot.columns = [f"{col}_amp" for col in amp_pivot.columns]
        else:
            amp_pivot = pd.DataFrame(index=all_patients.index)

        # Deletions (CNA value <= -2)
        del_df = cna_long[cna_long['CNA_value'] <= -2]
        if len(del_df) > 0:
            del_pivot = (del_df.pivot_table(index='PATIENT_ID', columns='Hugo_Symbol', values='CNA_value', aggfunc='count') > 0).astype(int)
            del_pivot.columns = [f"{col}_del" for col in del_pivot.columns]
        else:
            del_pivot = pd.DataFrame(index=all_patients.index)
    else:
        amp_pivot = pd.DataFrame(index=all_patients.index)
        del_pivot = pd.DataFrame(index=all_patients.index)
    
    # Join all alteration matrices
    genomic_matrix = all_patients.join([mut_pivot, amp_pivot, del_pivot]).fillna(0).astype(int)

    print(f"Genomic matrix shape: {genomic_matrix.shape}")
    print(f"Found {mut_pivot.shape[1]} mutation types, {amp_pivot.shape[1]} amplification types, {del_pivot.shape[1]} deletion types.")

    # --- 6. MERGE AND SAVE FINAL DATA ---
    print("\n--- Step 6: Merging clinical and genomic data and saving output ---")
    
    final_df = pd.merge(clinical_data, genomic_matrix, on='PATIENT_ID', how='left')
    final_df[genomic_matrix.columns] = final_df[genomic_matrix.columns].fillna(0).astype(int)

    output_file = os.path.join(PATH_OUTPUT, "bladder_cancer_clinical_genomic_data.csv")
    final_df.to_csv(output_file, index=False)
    
    print(f"Final merged data frame saved to: {output_file}")
    print("\nScript finished successfully.")

if __name__ == '__main__':
    main()