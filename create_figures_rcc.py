# create_figures_rcc.py
#
# DESCRIPTION:
# Creates publication-quality figures for RCC metastatic burden and genomic analysis
# Replicates figure styles from the reference paper
#
# USAGE:
# python create_figures_rcc.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test
import os
from matplotlib_venn import venn3
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10

def load_data():
    """Load the processed RCC data"""
    data_path = "analysis_data_rcc/bladder_cancer_clinical_genomic_data.csv"
    df = pd.read_csv(data_path)
    print(f"Loaded data with {len(df)} patients and {len(df.columns)} columns")
    
    # Convert OS_STATUS from text to numeric
    if 'OS_STATUS' in df.columns:
        if df['OS_STATUS'].dtype == 'object':
            print("Converting OS_STATUS from text to numeric...")
            df['OS_STATUS_NUMERIC'] = df['OS_STATUS'].str.extract('(\d+)').astype(float)
            df['OS_STATUS'] = df['OS_STATUS_NUMERIC']
            print(f"OS_STATUS distribution: {df['OS_STATUS'].value_counts().to_dict()}")
    
    return df

def create_figure_1(df):
    """Create Figure 1: Survival by MSC and metastatic sites"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Panel A: Kaplan-Meier curves by MSC groups
    print("\n--- Creating Panel A: Survival by MSC groups ---")
    
    kmf = KaplanMeierFitter()
    
    # Define colors for each group
    colors = {
        '0 sites': '#FFA500',      # Orange
        '1-2 sites': '#00FF00',    # Green
        '3-4 sites': '#FF0000',    # Red
        '>=5 sites': '#000000'     # Black
    }
    
    # Order groups
    msc_order = ['0 sites', '1-2 sites', '3-4 sites', '>=5 sites']
    
    for group in msc_order:
        mask = df['MSC_GROUP'] == group
        group_data = df[mask].copy()
        
        # Remove NaN values
        group_data = group_data.dropna(subset=['OS_MONTHS', 'OS_STATUS'])
        
        if len(group_data) > 0:
            kmf.fit(
                durations=group_data['OS_MONTHS'],
                event_observed=group_data['OS_STATUS'],
                label=f"{group} (n={len(group_data)})"
            )
            kmf.plot_survival_function(ax=ax1, ci_show=True, color=colors[group], linewidth=2)
    
    ax1.set_xlabel('Time (months)', fontsize=12)
    ax1.set_ylabel('Overall Survival Probability', fontsize=12)
    ax1.set_ylim([0.0, 1.05])
    ax1.legend(title='# of mets sites', loc='lower left', frameon=True)
    ax1.text(-0.1, 1.05, 'A.', transform=ax1.transAxes, fontsize=16, fontweight='bold')
    
    # Add p-value from log-rank test
    df_clean = df.dropna(subset=['OS_MONTHS', 'OS_STATUS', 'MSC_GROUP'])
    if len(df_clean) > 0:
        results = multivariate_logrank_test(
            df_clean['OS_MONTHS'],
            df_clean['MSC_GROUP'],
            df_clean['OS_STATUS']
        )
        p_value = results.p_value
        ax1.text(0.05, 0.15, f'p < 0.0001' if p_value < 0.0001 else f'p = {p_value:.4f}',
                transform=ax1.transAxes, fontsize=10)
    
    # Panel B: Forest plot for metastatic sites
    print("\n--- Creating Panel B: Forest plot for metastatic sites ---")
    
    # Find all metastatic site columns
    met_site_cols = [col for col in df.columns if col.endswith('_met')]
    
    if len(met_site_cols) > 0:
        hazard_ratios = []
        
        for site_col in met_site_cols:
            site_name = site_col.replace('_met', '').replace('_', ' ').title()
            
            # Only analyze if enough patients have this metastasis
            if df[site_col].sum() >= 5:
                # Prepare data for Cox model
                cox_data = df[['OS_MONTHS', 'OS_STATUS', site_col]].dropna()
                
                if len(cox_data) > 10:
                    try:
                        cph = CoxPHFitter()
                        cph.fit(cox_data, duration_col='OS_MONTHS', event_col='OS_STATUS')
                        
                        hr = cph.hazard_ratios_[site_col]
                        ci_lower = np.exp(cph.confidence_intervals_.loc[site_col, '95% lower-bound'])
                        ci_upper = np.exp(cph.confidence_intervals_.loc[site_col, '95% upper-bound'])
                        p_value = cph.summary.loc[site_col, 'p']
                        
                        hazard_ratios.append({
                            'site': site_name,
                            'hr': hr,
                            'ci_lower': ci_lower,
                            'ci_upper': ci_upper,
                            'p_value': p_value,
                            'n_patients': df[site_col].sum()
                        })
                    except Exception as e:
                        print(f"  Could not analyze {site_name}: {str(e)}")
        
        # Sort by hazard ratio
        hazard_ratios = sorted(hazard_ratios, key=lambda x: x['hr'], reverse=True)
        
        # Plot forest plot
        y_positions = range(len(hazard_ratios))
        
        for i, hr_data in enumerate(hazard_ratios):
            # Determine significance markers
            if hr_data['p_value'] < 0.001:
                sig_marker = '***'
            elif hr_data['p_value'] < 0.01:
                sig_marker = '**'
            elif hr_data['p_value'] < 0.05:
                sig_marker = '*'
            else:
                sig_marker = ''
            
            # Plot point and confidence interval
            ax2.plot([hr_data['ci_lower'], hr_data['ci_upper']], [i, i], 'k-', linewidth=1.5)
            ax2.plot(hr_data['hr'], i, 'ko', markersize=8, markerfacecolor='black')
            
            # Add significance marker
            if sig_marker:
                ax2.text(hr_data['ci_upper'] + 0.3, i, sig_marker, fontsize=12, va='center')
        
        # Add vertical line at HR=1
        ax2.axvline(x=1, color='gray', linestyle='--', linewidth=1)
        
        # Add "Mot-site count" at top with special formatting
        y_positions_with_msc = list(y_positions) + [len(hazard_ratios)]
        site_labels = [hr['site'] for hr in hazard_ratios] + ['Mot-site count']
        
        ax2.set_yticks(y_positions_with_msc)
        ax2.set_yticklabels(site_labels)
        ax2.set_xlabel('HR (95% CI) of Multi Variable Analysis', fontsize=12)
        
        if hazard_ratios:
            ax2.set_xlim([0, max([hr['ci_upper'] for hr in hazard_ratios]) + 1])
        
        ax2.spines['right'].set_visible(False)
        ax2.spines['top'].set_visible(False)
        ax2.text(-0.1, 1.05, 'B.', transform=ax2.transAxes, fontsize=16, fontweight='bold')
        
        # Add significance legend
        ax2.text(0.98, 0.02, '* p<0.05\n** p<0.01\n*** p<0.001', 
                transform=ax2.transAxes, fontsize=8, ha='right', va='bottom')
    
    plt.tight_layout()
    plt.savefig('analysis_data_rcc/Figure1_Survival_MSC_Metastases.png', dpi=300, bbox_inches='tight')
    plt.savefig('analysis_data_rcc/Figure1_Survival_MSC_Metastases.pdf', bbox_inches='tight')
    print("\n✓ Figure 1 saved!")
    plt.close()

def create_figure_2(df):
    """Create Figure 2: Genomic alterations and survival"""
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, :])
    
    # Panel A: Gene alteration frequencies
    print("\n--- Creating Panel A: Gene alteration frequencies ---")
    
    # Find top altered genes
    gene_cols = [col for col in df.columns if col.endswith('_mut') or col.endswith('_amp') or col.endswith('_del')]
    gene_freq = []
    
    for col in gene_cols:
        gene_name = col.rsplit('_', 1)[0]
        alt_type = col.rsplit('_', 1)[1]
        freq = (df[col].sum() / len(df)) * 100
        
        if freq > 2:  # Only genes altered in >2% of patients
            gene_freq.append({
                'gene': gene_name,
                'type': alt_type,
                'frequency': freq,
                'count': df[col].sum()
            })
    
    # Group by gene and get top genes
    gene_totals = {}
    for item in gene_freq:
        gene = item['gene']
        if gene not in gene_totals:
            gene_totals[gene] = 0
        gene_totals[gene] += item['frequency']
    
    top_genes = sorted(gene_totals.items(), key=lambda x: x[1], reverse=True)[:10]
    top_gene_names = [g[0] for g in top_genes]
    
    # Create stacked bar chart
    gene_data = {gene: {'mut': 0, 'amp': 0, 'del': 0} for gene in top_gene_names}
    
    for item in gene_freq:
        if item['gene'] in top_gene_names:
            gene_data[item['gene']][item['type']] = item['frequency']
    
    x_pos = np.arange(len(top_gene_names))
    muts = [gene_data[g]['mut'] for g in top_gene_names]
    amps = [gene_data[g]['amp'] for g in top_gene_names]
    dels = [gene_data[g]['del'] for g in top_gene_names]
    
    ax_a.barh(x_pos, muts, color='#000000', label='Mutation')
    ax_a.barh(x_pos, amps, left=muts, color='#FFA500', label='Amplification')
    ax_a.barh(x_pos, dels, left=np.array(muts)+np.array(amps), color='#FFD700', label='Deletion')
    
    ax_a.set_yticks(x_pos)
    ax_a.set_yticklabels(top_gene_names)
    ax_a.set_xlabel('Alteration frequency (%)', fontsize=12)
    ax_a.legend(loc='lower right', fontsize=8)
    ax_a.text(-0.15, 1.05, 'A.', transform=ax_a.transAxes, fontsize=16, fontweight='bold')
    
    # Panel B: Venn diagram
    print("\n--- Creating Panel B: Venn diagram ---")
    
    if len(top_gene_names) >= 3:
        gene1_col = f"{top_gene_names[0]}_mut"
        gene2_col = f"{top_gene_names[1]}_mut"
        gene3_col = f"{top_gene_names[2]}_mut"
        
        if gene1_col in df.columns and gene2_col in df.columns and gene3_col in df.columns:
            set1 = set(df[df[gene1_col] == 1].index)
            set2 = set(df[df[gene2_col] == 1].index)
            set3 = set(df[df[gene3_col] == 1].index)
            
            venn3([set1, set2, set3], 
                  set_labels=(top_gene_names[0], top_gene_names[1], top_gene_names[2]),
                  ax=ax_b)
            ax_b.text(-0.15, 1.05, 'B.', transform=ax_b.transAxes, fontsize=16, fontweight='bold')
    
    # Panel C: Forest plot for gene alterations
    print("\n--- Creating Panel C: Forest plot for genes ---")
    
    gene_hazards = []
    
    for gene in top_gene_names[:5]:
        gene_cols_for_gene = [col for col in df.columns if col.startswith(f"{gene}_")]
        
        if gene_cols_for_gene:
            df[f'{gene}_any'] = df[gene_cols_for_gene].max(axis=1)
            
            if df[f'{gene}_any'].sum() >= 10:
                cox_data = df[['OS_MONTHS', 'OS_STATUS', f'{gene}_any']].dropna()
                
                if len(cox_data) > 10:
                    try:
                        cph = CoxPHFitter()
                        cph.fit(cox_data, duration_col='OS_MONTHS', event_col='OS_STATUS')
                        
                        hr = cph.hazard_ratios_[f'{gene}_any']
                        ci_lower = np.exp(cph.confidence_intervals_.loc[f'{gene}_any', '95% lower-bound'])
                        ci_upper = np.exp(cph.confidence_intervals_.loc[f'{gene}_any', '95% upper-bound'])
                        p_value = cph.summary.loc[f'{gene}_any', 'p']
                        
                        gene_hazards.append({
                            'gene': gene,
                            'hr': hr,
                            'ci_lower': ci_lower,
                            'ci_upper': ci_upper,
                            'p_value': p_value
                        })
                    except Exception as e:
                        print(f"  Could not analyze {gene}: {str(e)}")
    
    if gene_hazards:
        y_pos = range(len(gene_hazards))
        
        for i, data in enumerate(gene_hazards):
            if data['p_value'] < 0.001:
                sig = '***'
            elif data['p_value'] < 0.01:
                sig = '**'
            elif data['p_value'] < 0.05:
                sig = '*'
            else:
                sig = ''
            
            ax_c.plot([data['ci_lower'], data['ci_upper']], [i, i], 'k-', linewidth=1.5)
            ax_c.plot(data['hr'], i, 'ko', markersize=8)
            
            if sig:
                ax_c.text(data['ci_upper'] + 0.5, i, sig, fontsize=12)
        
        ax_c.axvline(x=1, color='gray', linestyle='--', linewidth=1)
        ax_c.set_yticks(y_pos)
        ax_c.set_yticklabels([d['gene'] for d in gene_hazards])
        ax_c.set_xlabel('Hazard Ratio (95% CI)', fontsize=12)
        ax_c.text(-0.15, 1.05, 'C.', transform=ax_c.transAxes, fontsize=16, fontweight='bold')
    
    # Panel D: Survival by gene combination
    print("\n--- Creating Panel D: Survival by gene combination ---")
    
    if len(top_gene_names) >= 2:
        gene1 = top_gene_names[0]
        gene2 = top_gene_names[1]
        
        df[f'{gene1}_status'] = df[[col for col in df.columns if col.startswith(f"{gene1}_")]].max(axis=1)
        df[f'{gene2}_status'] = df[[col for col in df.columns if col.startswith(f"{gene2}_")]].max(axis=1)
        
        df['gene_combo'] = 'Neither'
        df.loc[(df[f'{gene1}_status'] == 1) & (df[f'{gene2}_status'] == 0), 'gene_combo'] = f'{gene1} only'
        df.loc[(df[f'{gene1}_status'] == 0) & (df[f'{gene2}_status'] == 1), 'gene_combo'] = f'{gene2} only'
        df.loc[(df[f'{gene1}_status'] == 1) & (df[f'{gene2}_status'] == 1), 'gene_combo'] = 'Both'
        
        kmf = KaplanMeierFitter()
        
        colors_combo = {
            'Neither': '#00FF00',
            f'{gene1} only': '#0000FF',
            f'{gene2} only': '#FF69B4',
            'Both': '#FF0000'
        }
        
        for group in ['Neither', f'{gene1} only', f'{gene2} only', 'Both']:
            if group in df['gene_combo'].values:
                mask = df['gene_combo'] == group
                group_data = df[mask].dropna(subset=['OS_MONTHS', 'OS_STATUS'])
                
                if len(group_data) > 5:
                    kmf.fit(
                        durations=group_data['OS_MONTHS'],
                        event_observed=group_data['OS_STATUS'],
                        label=f"{group} (n={len(group_data)})"
                    )
                    kmf.plot_survival_function(ax=ax_d, color=colors_combo[group], linewidth=2)
        
        ax_d.set_xlabel('Time (months)', fontsize=12)
        ax_d.set_ylabel('Overall Survival Probability', fontsize=12)
        ax_d.legend(loc='lower left')
        ax_d.text(-0.05, 1.05, 'D.', transform=ax_d.transAxes, fontsize=16, fontweight='bold')
    
    plt.savefig('analysis_data_rcc/Figure2_Genomic_Alterations.png', dpi=300, bbox_inches='tight')
    plt.savefig('analysis_data_rcc/Figure2_Genomic_Alterations.pdf', bbox_inches='tight')
    print("\n✓ Figure 2 saved!")
    plt.close()

def main():
    """Main function"""
    print("="*60)
    print("Creating RCC Figures")
    print("="*60)
    
    df = load_data()
    
    create_figure_1(df)
    create_figure_2(df)
    
    print("\n" + "="*60)
    print("✓ All figures created successfully!")
    print("="*60)
    print("\nFigures saved to:")
    print("  - analysis_data_rcc/Figure1_Survival_MSC_Metastases.png/pdf")
    print("  - analysis_data_rcc/Figure2_Genomic_Alterations.png/pdf")

if __name__ == '__main__':
    main()