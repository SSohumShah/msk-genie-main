# check_columns.py
import pandas as pd

df = pd.read_csv('analysis_data_rcc/bladder_cancer_clinical_genomic_data.csv')

print("Looking for survival-related columns:")
survival_cols = [col for col in df.columns if any(word in col.upper() for word in ['SURV', 'MONTH', 'STATUS', 'DEAD', 'ALIVE', 'OS', 'PFS', 'TIME', 'DAYS'])]
print(survival_cols)

print("\nFirst few column names:")
print(df.columns.tolist()[:30])

print("\nSample of first few rows:")
print(df.head())