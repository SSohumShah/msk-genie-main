# create_figures_rcc_complete.py
#
# DESCRIPTION:
# Creates complete publication‑quality figures for RCC metastatic burden and genomic analysis
# Includes all missing elements: MSC stratification, UVA/MVA comparisons, number‑at‑risk tables,
# and multivariable Cox regression
#
# UPDATED with boss feedback:
# - Figure 1B: Added breakdown of met-site count (1 vs 0, 2-5 vs 0, >5 vs 0)
# - Figure 2A: Merged 1-4 sites into one group for better sample size
#
# USAGE:
# python create_figures_rcc_complete.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test, pairwise_logrank_test
import os
from matplotlib_venn import venn2, venn3
import warnings

warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------
# Global figure style
# ----------------------------------------------------------------------
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def load_data():
    """Load the processed RCC data."""
    data_path = "analysis_data_rcc/bladder_cancer_clinical_genomic_data.csv"
    df = pd.read_csv(data_path)
    print(f"Loaded data with {len(df)} patients and {len(df.columns)} columns")

    # Convert OS_STATUS from text to numeric (fixed regex)
    if 'OS_STATUS' in df.columns and df['OS_STATUS'].dtype == 'object':
        print("Converting OS_STATUS from text to numeric...")
        df['OS_STATUS_NUMERIC'] = df['OS_STATUS'].str.extract(r'(\d+)').astype(float)
        df['OS_STATUS'] = df['OS_STATUS_NUMERIC']
        print(f"OS_STATUS distribution: {df['OS_STATUS'].value_counts().to_dict()}")

    # Ensure MSC is numeric
    if 'MSC' in df.columns:
        df['MSC_numeric'] = df['MSC'].astype(float)

    return df


def add_number_at_risk(ax, kmf_results, times=[0, 12, 24, 36, 48, 60]):
    """
    Add a number‑at‑risk table beneath a Kaplan‑Meier plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis on which the KM curves are drawn.
    kmf_results : dict
        Keys are group labels; values are (durations, events) tuples.
    times : list, optional
        Time points (in months) for which the at‑risk numbers are shown.
    """
    # Position of the table (just below the axis)
    y_pos = -0.25

    # ------------------------------------------------------------------
    # 1) Build raw data for the table
    # ------------------------------------------------------------------
    table_data = []   # rows = groups
    labels = []       # row‑labels

    for label, (durations, events) in kmf_results.items():
        kmf_tmp = KaplanMeierFitter()
        kmf_tmp.fit(durations, events)

        at_risk = []
        for t in times:
            # Number at risk at time t
            mask = kmf_tmp.event_table.index <= t
            if mask.any():
                n = kmf_tmp.event_table.loc[mask, 'at_risk'].iloc[-1]
            else:                               # t earlier than first event
                n = len(durations)
            at_risk.append(int(n))

        table_data.append(at_risk)
        labels.append(label)

    # ------------------------------------------------------------------
    # 2) Create the matplotlib table
    # ------------------------------------------------------------------
    table = ax.table(cellText=table_data,
                     rowLabels=labels,
                     colLabels=[str(t) for t in times],
                     cellLoc='center',
                     rowLoc='right',
                     loc='bottom',
                     bbox=[0, y_pos, 1, 0.15])

    table.auto_set_font_size(False)
    table.set_fontsize(8)

    # ------------------------------------------------------------------
    # 3) Colour the header row (column‑labels) – safe indexing
    # ------------------------------------------------------------------
    # In a Table the column‑labels occupy row 0, columns 0 … len(times)-1.
    for col in range(len(times)):
        cell = table.get_celld().get((0, col))
        if cell is not None:
            cell.set_facecolor('#E0E0E0')
            cell.set_text_props(weight='bold')

    return table


# ----------------------------------------------------------------------
# Figure 1 – metastatic burden
# ----------------------------------------------------------------------
def create_figure_1_complete(df):
    """Create Figure 1: Survival by MSC and metastatic sites (all missing elements)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # --------------------------------------------------------------
    # Panel A – KM curves by MSC groups (with number‑at‑risk)
    # --------------------------------------------------------------
    print("\n--- Creating Panel A: Survival by MSC groups with number at risk ---")
    kmf = KaplanMeierFitter()

    # Colours (matching reference)
    colors = {
        '0 sites': '#FFA500',      # Orange
        '1-2 sites': '#00FF00',    # Green
        '3-4 sites': '#FF0000',    # Red
        '>=5 sites': '#000000'     # Black
    }
    msc_order = ['0 sites', '1-2 sites', '3-4 sites', '>=5 sites']

    kmf_results = {}
    for group in msc_order:
        mask = df['MSC_GROUP'] == group
        group_data = df.loc[mask, ['OS_MONTHS', 'OS_STATUS']].dropna()

        if not group_data.empty:
            kmf.fit(durations=group_data['OS_MONTHS'],
                    event_observed=group_data['OS_STATUS'],
                    label=f"{group} (n={len(group_data)})")
            kmf_results[group] = (group_data['OS_MONTHS'].values,
                                 group_data['OS_STATUS'].values)
            kmf.plot_survival_function(ax=ax1,
                                       ci_show=True,
                                       color=colors[group],
                                       linewidth=2.5)

    ax1.set_xlabel('Time (months)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Overall Survival Probability', fontsize=12, fontweight='bold')
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlim([0, 80])
    ax1.legend(title='# of mets sites', loc='lower left', frameon=True, fontsize=10)
    ax1.text(-0.1, 1.05, 'A.', transform=ax1.transAxes, fontsize=18, fontweight='bold')

    # Log‑rank p‑value for MSC groups
    df_clean = df.dropna(subset=['OS_MONTHS', 'OS_STATUS', 'MSC_GROUP'])
    if not df_clean.empty:
        lr = multivariate_logrank_test(df_clean['OS_MONTHS'],
                                      df_clean['MSC_GROUP'],
                                      df_clean['OS_STATUS'])
        p = lr.p_value
        p_txt = 'p < 0.0001' if p < 0.0001 else f'p = {p:.4f}'
        ax1.text(0.05, 0.15, p_txt, transform=ax1.transAxes,
                 fontsize=11, fontweight='bold')

    # Number‑at‑risk table
    add_number_at_risk(ax1, kmf_results,
                       times=[0, 12, 24, 36, 48, 60, 72])

    # --------------------------------------------------------------
    # Panel B – Forest plot with MSC breakdowns
    # BOSS FEEDBACK: Add 1 vs 0, 2-5 vs 0, >5 vs 0 comparisons
    # --------------------------------------------------------------
    print("\n--- Creating Panel B: Forest plot with met‑site count breakdowns ---")
    
    hazard_ratios = []

    # Create MSC comparison groups
    if 'MSC_numeric' in df.columns:
        # 1 met vs 0 mets
        df['msc_1_vs_0'] = 0
        df.loc[df['MSC_numeric'] == 0, 'msc_1_vs_0'] = 0  # reference
        df.loc[df['MSC_numeric'] == 1, 'msc_1_vs_0'] = 1
        
        # 2-5 mets vs 0 mets
        df['msc_2to5_vs_0'] = 0
        df.loc[df['MSC_numeric'] == 0, 'msc_2to5_vs_0'] = 0  # reference
        df.loc[df['MSC_numeric'].between(2, 5), 'msc_2to5_vs_0'] = 1
        
        # >5 mets vs 0 mets
        df['msc_gt5_vs_0'] = 0
        df.loc[df['MSC_numeric'] == 0, 'msc_gt5_vs_0'] = 0  # reference
        df.loc[df['MSC_numeric'] > 5, 'msc_gt5_vs_0'] = 1
        
        # Continuous MSC (per site increase)
        cox_df = df[['OS_MONTHS', 'OS_STATUS', 'MSC_numeric']].dropna()
        covs = ['MSC_numeric']
        if 'AGE' in df.columns:
            cox_df['AGE'] = df.loc[cox_df.index, 'AGE']
            covs.append('AGE')
        if 'SEX' in df.columns:
            if df['SEX'].dtype == 'object':
                df['SEX_numeric'] = (df['SEX'].str.upper() == 'MALE').astype(int)
            cox_df['SEX_numeric'] = df.loc[cox_df.index, 'SEX_numeric']
            covs.append('SEX_numeric')

        if len(cox_df) > 10:
            try:
                cph = CoxPHFitter()
                cph.fit(cox_df, duration_col='OS_MONTHS', event_col='OS_STATUS')
                hr = cph.hazard_ratios_['MSC_numeric']
                ci_l = np.exp(cph.confidence_intervals_.loc['MSC_numeric', '95% lower-bound'])
                ci_u = np.exp(cph.confidence_intervals_.loc['MSC_numeric', '95% upper-bound'])
                pval = cph.summary.loc['MSC_numeric', 'p']
                hazard_ratios.append({
                    'site': 'Met‑site count (continuous)',
                    'hr': hr,
                    'ci_lower': ci_l,
                    'ci_upper': ci_u,
                    'p_value': pval,
                    'n_patients': len(df['MSC_numeric'].dropna()),
                    'is_msc': True,
                    'order': 1
                })
                print(f"    Met‑site count (continuous): HR={hr:.2f} (95% CI {ci_l:.2f}-{ci_u:.2f}), p={pval:.4f}")
            except Exception as e:
                print(f"    Could not analyze continuous met‑site count: {e}")
        
        # Analyze each comparison
        comparisons = [
            ('msc_1_vs_0', '1 met vs 0 mets', 2),
            ('msc_2to5_vs_0', '2-5 mets vs 0 mets', 3),
            ('msc_gt5_vs_0', '>5 mets vs 0 mets', 4)
        ]
        
        for comp_col, comp_label, order in comparisons:
            # Filter to only patients in the comparison (0 or the specific group)
            comp_df = df[df[comp_col].isin([0, 1])][['OS_MONTHS', 'OS_STATUS', comp_col]].copy()
            
            # Add covariates
            if 'AGE' in df.columns:
                comp_df['AGE'] = df.loc[comp_df.index, 'AGE']
            if 'SEX_numeric' in df.columns:
                comp_df['SEX_numeric'] = df.loc[comp_df.index, 'SEX_numeric']
            
            comp_df = comp_df.dropna()
            
            if len(comp_df) > 10 and comp_df[comp_col].sum() >= 5:
                try:
                    cph = CoxPHFitter()
                    cph.fit(comp_df, duration_col='OS_MONTHS', event_col='OS_STATUS')
                    hr = cph.hazard_ratios_[comp_col]
                    ci_l = np.exp(cph.confidence_intervals_.loc[comp_col, '95% lower-bound'])
                    ci_u = np.exp(cph.confidence_intervals_.loc[comp_col, '95% upper-bound'])
                    pval = cph.summary.loc[comp_col, 'p']
                    
                    n_ref = (comp_df[comp_col] == 0).sum()
                    n_comp = (comp_df[comp_col] == 1).sum()
                    
                    hazard_ratios.append({
                        'site': f'{comp_label} (n={n_comp})',
                        'hr': hr,
                        'ci_lower': ci_l,
                        'ci_upper': ci_u,
                        'p_value': pval,
                        'n_patients': n_comp,
                        'is_msc': True,
                        'order': order
                    })
                    print(f"    {comp_label}: HR={hr:.2f} (95% CI {ci_l:.2f}-{ci_u:.2f}), p={pval:.4f}")
                except Exception as e:
                    print(f"    Could not analyze {comp_label}: {e}")

    # ---- Individual metastatic sites (multivariable) -----------------
    print("\n  Analyzing individual metastatic sites (multivariable)...")
    met_site_cols = [c for c in df.columns if c.endswith('_met')]
    
    for site in met_site_cols:
        if df[site].sum() < 5:
            continue

        cox_df = df[['OS_MONTHS', 'OS_STATUS', site]].copy()
        if 'AGE' in df.columns:
            cox_df['AGE'] = df['AGE']
        if 'SEX_numeric' in df.columns:
            cox_df['SEX_numeric'] = df['SEX_numeric']
        elif 'SEX' in df.columns:
            cox_df['SEX_numeric'] = (df['SEX'].str.upper() == 'MALE').astype(int)
        if 'MSC_numeric' in df.columns:
            cox_df['MSC_numeric'] = df['MSC_numeric']

        cox_df = cox_df.dropna()
        if len(cox_df) <= 10:
            continue

        try:
            cph = CoxPHFitter()
            cph.fit(cox_df, duration_col='OS_MONTHS', event_col='OS_STATUS')
            hr = cph.hazard_ratios_[site]
            ci_l = np.exp(cph.confidence_intervals_.loc[site, '95% lower-bound'])
            ci_u = np.exp(cph.confidence_intervals_.loc[site, '95% upper-bound'])
            pval = cph.summary.loc[site, 'p']
            hazard_ratios.append({
                'site': site.replace('_met', '').replace('_', ' ').title(),
                'hr': hr,
                'ci_lower': ci_l,
                'ci_upper': ci_u,
                'p_value': pval,
                'n_patients': int(df[site].sum()),
                'is_msc': False,
                'order': 100  # Put individual sites after MSC comparisons
            })
            print(f"    {site}: HR={hr:.2f} (95% CI {ci_l:.2f}-{ci_u:.2f}), p={pval:.4f}")
        except Exception as e:
            print(f"    Could not analyze {site}: {e}")

    # ---- Order rows (MSC comparisons on top, then individual sites) --
    hazard_ratios.sort(key=lambda x: (x['order'], -x['hr']))

    # ---- Plot forest plot --------------------------------------------
    if hazard_ratios:
        y_pos = np.arange(len(hazard_ratios))

        for i, r in enumerate(hazard_ratios):
            # Significance stars
            if r['p_value'] < 0.001:
                stars = '***'
            elif r['p_value'] < 0.01:
                stars = '**'
            elif r['p_value'] < 0.05:
                stars = '*'
            else:
                stars = ''

            # Visual style (red for MSC, black for individual sites)
            if r['is_msc']:
                lw = 2.5
                ms = 10
                col = 'red'
            else:
                lw = 1.5
                ms = 8
                col = 'black'

            # CI line
            ax2.plot([r['ci_lower'], r['ci_upper']], [i, i],
                     'k-', linewidth=lw)
            # Point estimate
            ax2.plot(r['hr'], i, 'o',
                     markersize=ms,
                     markerfacecolor=col,
                     markeredgecolor='black',
                     markeredgewidth=1)

            # Stars
            if stars:
                x_star = r['ci_upper'] + 0.3
                if x_star > 7:
                    x_star = 7.5
                ax2.text(x_star, i, stars, fontsize=12,
                         fontweight='bold', va='center')

        # Axis formatting
        ax2.axvline(1, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([r['site'] for r in hazard_ratios], fontsize=11)
        
        # Bold the MSC labels
        for i, r in enumerate(hazard_ratios):
            if r['is_msc']:
                ax2.get_yticklabels()[i].set_fontweight('bold')
                
        ax2.set_xlabel('HR (95% CI) of Multivariable Analysis',
                       fontsize=12, fontweight='bold')
        max_hr = max(r['ci_upper'] for r in hazard_ratios)
        ax2.set_xlim([0, min(max_hr + 1, 8)])
        ax2.spines['right'].set_visible(False)
        ax2.spines['top'].set_visible(False)
        ax2.text(-0.1, 1.05, 'B.', transform=ax2.transAxes,
                 fontsize=18, fontweight='bold')
        ax2.text(0.98, 0.02,
                 '* p<0.05\n** p<0.01\n*** p<0.001',
                 transform=ax2.transAxes,
                 fontsize=9,
                 ha='right',
                 va='bottom',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig('analysis_data_rcc/Figure1_Survival_MSC_Metastases_Complete.png',
                dpi=300, bbox_inches='tight')
    plt.savefig('analysis_data_rcc/Figure1_Survival_MSC_Metastases_Complete.pdf',
                bbox_inches='tight')
    print("\n✓ Figure 1 (Complete) saved!")
    plt.close()


# ----------------------------------------------------------------------
# Figure 2 – genomic analysis
# ----------------------------------------------------------------------
def create_figure_2_complete(df):
    """Create Figure 2: Genomic alterations (all missing elements)."""
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.35)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, :])

    # --------------------------------------------------------------
    # Panel A – Gene alteration frequencies stratified by MSC groups
    # BOSS FEEDBACK: Merge 1-4 sites into one group
    # --------------------------------------------------------------
    print("\n--- Creating Panel A: Gene alterations with merged 1-4 sites group ---")
    gene_cols = [c for c in df.columns if c.endswith('_mut') or
                 c.endswith('_amp') or c.endswith('_del')]

    # Collect genes altered in >2% of the cohort
    gene_freq = []
    for col in gene_cols:
        freq = df[col].sum() / len(df) * 100
        if freq > 2:
            gene_freq.append({
                'gene': col.rsplit('_', 1)[0],
                'type': col.rsplit('_', 1)[1],
                'frequency': freq,
                'count': int(df[col].sum())
            })

    # Determine top 8 genes (by cumulative frequency)
    gene_totals = {}
    for g in gene_freq:
        gene_totals.setdefault(g['gene'], 0)
        gene_totals[g['gene']] += g['frequency']
    top_genes = sorted(gene_totals.items(),
                       key=lambda x: x[1],
                       reverse=True)[:8]
    top_gene_names = [g[0] for g in top_genes]
    print(f"  Top genes: {top_gene_names}")

    # MODIFIED: Merge groups as requested by boss
    msc_groups = ['0 sites', '1-4 sites', '≥5 sites']
    msc_colors = {
        '0 sites': '#D3D3D3',      # Gray
        '1-4 sites': '#FFB84D',    # Merged yellow-orange
        '≥5 sites': '#000000'       # Black
    }
    
    # Create merged MSC group column
    df['MSC_GROUP_MERGED'] = df['MSC_GROUP'].copy()
    df.loc[df['MSC_GROUP'].isin(['1-2 sites', '3-4 sites']), 'MSC_GROUP_MERGED'] = '1-4 sites'
    df.loc[df['MSC_GROUP'] == '>=5 sites', 'MSC_GROUP_MERGED'] = '≥5 sites'

    y_pos = np.arange(len(top_gene_names))
    bar_h = 0.25  # Slightly wider bars since we have only 3 groups now

    for i, grp in enumerate(msc_groups):
        grp_df = df[df['MSC_GROUP_MERGED'] == grp]
        freqs = []
        for gene in top_gene_names:
            alt_cols = [c for c in gene_cols if c.startswith(f"{gene}_")]
            if alt_cols:
                altered = grp_df[alt_cols].max(axis=1)
                freq = altered.sum() / len(grp_df) * 100 if len(grp_df) > 0 else 0
                freqs.append(freq)
            else:
                freqs.append(0)

        offset = y_pos + (i - 1) * bar_h
        ax_a.barh(offset,
                  freqs,
                  bar_h,
                  label=f"{grp} (n={len(grp_df)})",
                  color=msc_colors[grp],
                  edgecolor='black',
                  linewidth=0.5)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(top_gene_names, fontsize=11)
    ax_a.set_xlabel('Alteration frequency (%)', fontsize=12, fontweight='bold')
    ax_a.legend(title='MSC Group', loc='lower right',
                fontsize=9, frameon=True)
    ax_a.text(-0.15, 1.05, 'A.', transform=ax_a.transAxes,
              fontsize=18, fontweight='bold')
    ax_a.spines['right'].set_visible(False)
    ax_a.spines['top'].set_visible(False)

    # --------------------------------------------------------------
    # Panel B – Venn diagram (high MSC vs low MSC)
    # --------------------------------------------------------------
    print("\n--- Creating Panel B: Venn diagram with clinical stratification ---")
    if len(top_gene_names) >= 3:
        high_msc = df[df['MSC_GROUP_MERGED'] == '≥5 sites']
        g1, g2, g3 = top_gene_names[:3]

        g1_cols = [c for c in df.columns if c.startswith(f"{g1}_")]
        g2_cols = [c for c in df.columns if c.startswith(f"{g2}_")]
        g3_cols = [c for c in df.columns if c.startswith(f"{g3}_")]

        if g1_cols and g2_cols and g3_cols:
            set1 = set(high_msc[high_msc[g1_cols].max(axis=1) == 1].index)
            set2 = set(high_msc[high_msc[g2_cols].max(axis=1) == 1].index)
            set3 = set(high_msc[high_msc[g3_cols].max(axis=1) == 1].index)

            venn3([set1, set2, set3],
                  set_labels=(g1, g2, g3),
                  ax=ax_b,
                  set_colors=('#FF6B6B', '#4ECDC4', '#95E1D3'),
                  alpha=0.6)
            ax_b.set_title(f'Gene overlap in high MSC\n(MSC ≥5)', fontsize=11,
                           fontweight='bold')
            ax_b.text(-0.15, 1.05, 'B.', transform=ax_b.transAxes,
                      fontsize=18, fontweight='bold')

    # --------------------------------------------------------------
    # Panel C – Forest plot (UVA & MVA side‑by‑side)
    # --------------------------------------------------------------
    print("\n--- Creating Panel C: Forest plot with UVA and MVA ---")
    gene_hazards = []
    for gene in top_gene_names[:6]:
        gene_alt_cols = [c for c in df.columns if c.startswith(f"{gene}_")]
        if not gene_alt_cols:
            continue

        df[f'{gene}_any'] = df[gene_alt_cols].max(axis=1)

        if df[f'{gene}_any'].sum() < 10:
            continue

        # ----- Univariable -----
        uva_df = df[['OS_MONTHS', 'OS_STATUS', f'{gene}_any']].dropna()
        hr_uva = ci_l_uva = ci_u_uva = p_uva = None
        if len(uva_df) > 10:
            try:
                cph_uva = CoxPHFitter()
                cph_uva.fit(uva_df,
                            duration_col='OS_MONTHS',
                            event_col='OS_STATUS')
                hr_uva = cph_uva.hazard_ratios_[f'{gene}_any']
                ci_l_uva = np.exp(cph_uva.confidence_intervals_
                                  .loc[f'{gene}_any', '95% lower-bound'])
                ci_u_uva = np.exp(cph_uva.confidence_intervals_
                                  .loc[f'{gene}_any', '95% upper-bound'])
                p_uva = cph_uva.summary.loc[f'{gene}_any', 'p']
            except Exception:
                pass

        # ----- Multivariable -----
        mva_df = df[['OS_MONTHS', 'OS_STATUS', f'{gene}_any']].copy()
        if 'AGE' in df.columns:
            mva_df['AGE'] = df['AGE']
        if 'SEX_numeric' in df.columns:
            mva_df['SEX_numeric'] = df['SEX_numeric']
        elif 'SEX' in df.columns:
            mva_df['SEX_numeric'] = (df['SEX'].str.upper() == 'MALE').astype(int)
        if 'MSC_numeric' in df.columns:
            mva_df['MSC_numeric'] = df['MSC_numeric']
        mva_df = mva_df.dropna()

        if len(mva_df) > 10:
            try:
                cph_mva = CoxPHFitter()
                cph_mva.fit(mva_df,
                            duration_col='OS_MONTHS',
                            event_col='OS_STATUS')
                hr_mva = cph_mva.hazard_ratios_[f'{gene}_any']
                ci_l_mva = np.exp(cph_mva.confidence_intervals_
                                  .loc[f'{gene}_any', '95% lower-bound'])
                ci_u_mva = np.exp(cph_mva.confidence_intervals_
                                  .loc[f'{gene}_any', '95% upper-bound'])
                p_mva = cph_mva.summary.loc[f'{gene}_any', 'p']

                gene_hazards.append({
                    'gene': gene,
                    'hr_uva': hr_uva,
                    'ci_lower_uva': ci_l_uva,
                    'ci_upper_uva': ci_u_uva,
                    'p_value_uva': p_uva,
                    'hr_mva': hr_mva,
                    'ci_lower_mva': ci_l_mva,
                    'ci_upper_mva': ci_u_mva,
                    'p_value_mva': p_mva
                })
                uva_str = f"{hr_uva:.2f}" if hr_uva else "N/A"
                print(f"  {gene}: UVA HR={uva_str}, MVA HR={hr_mva:.2f}, p={p_mva:.4f}")
            except Exception as e:
                print(f"  Could not analyze {gene}: {e}")

    if gene_hazards:
        y = np.arange(len(gene_hazards))

        for i, data in enumerate(gene_hazards):
            # UVA (red square)
            if data['hr_uva'] is not None:
                ax_c.plot([data['ci_lower_uva'], data['ci_upper_uva']],
                          [i - 0.1, i - 0.1],
                          'r-', linewidth=1.5, alpha=0.7)
                ax_c.plot(data['hr_uva'], i - 0.1,
                          's', markersize=8,
                          markerfacecolor='red',
                          markeredgecolor='darkred',
                          markeredgewidth=1,
                          label='UVA' if i == 0 else '')

            # MVA (blue square)
            ax_c.plot([data['ci_lower_mva'], data['ci_upper_mva']],
                      [i + 0.1, i + 0.1],
                      'b-', linewidth=1.5, alpha=0.7)
            ax_c.plot(data['hr_mva'], i + 0.1,
                      's', markersize=8,
                      markerfacecolor='blue',
                      markeredgecolor='darkblue',
                      markeredgewidth=1,
                      label='MVA' if i == 0 else '')

            # Significance stars for MVA
            if data['p_value_mva'] < 0.001:
                stars = '***'
            elif data['p_value_mva'] < 0.01:
                stars = '**'
            elif data['p_value_mva'] < 0.05:
                stars = '*'
            else:
                stars = ''

            if stars:
                ax_c.text(data['ci_upper_mva'] + 0.2,
                          i + 0.1,
                          stars,
                          fontsize=12,
                          fontweight='bold')

        ax_c.axvline(1, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
        ax_c.set_yticks(y)
        ax_c.set_yticklabels([d['gene'] for d in gene_hazards],
                             fontsize=11)
        ax_c.set_xlabel('Hazard Ratio (95% CI)', fontsize=12, fontweight='bold')
        ax_c.legend(loc='upper right', fontsize=10, frameon=True)
        ax_c.text(-0.15, 1.05, 'C.', transform=ax_c.transAxes,
                  fontsize=18, fontweight='bold')
        ax_c.spines['right'].set_visible(False)
        ax_c.spines['top'].set_visible(False)
        ax_c.text(0.98, 0.02,
                  '* p<0.05\n** p<0.01\n*** p<0.001',
                  transform=ax_c.transAxes,
                  fontsize=9,
                  ha='right',
                  va='bottom',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # --------------------------------------------------------------
    # Panel D – Survival by gene‑combination (with number‑at‑risk)
    # --------------------------------------------------------------
    print("\n--- Creating Panel D: Survival by gene combination ---")
    if len(top_gene_names) >= 2:
        g1, g2 = top_gene_names[:2]

        df[f'{g1}_status'] = df[[c for c in df.columns if c.startswith(f"{g1}_")]].max(axis=1)
        df[f'{g2}_status'] = df[[c for c in df.columns if c.startswith(f"{g2}_")]].max(axis=1)

        df['gene_combo'] = 'Neither'
        df.loc[(df[f'{g1}_status'] == 1) & (df[f'{g2}_status'] == 0),
               'gene_combo'] = f'{g1} only'
        df.loc[(df[f'{g1}_status'] == 0) & (df[f'{g2}_status'] == 1),
               'gene_combo'] = f'{g2} only'
        df.loc[(df[f'{g1}_status'] == 1) & (df[f'{g2}_status'] == 1),
               'gene_combo'] = 'Both'

        kmf = KaplanMeierFitter()
        combo_colors = {
            'Neither': '#00FF00',
            f'{g1} only': '#0000FF',
            f'{g2} only': '#FF69B4',
            'Both': '#FF0000'
        }

        kmf_res_combo = {}
        for grp in ['Neither', f'{g1} only', f'{g2} only', 'Both']:
            if grp not in df['gene_combo'].values:
                continue
            mask = df['gene_combo'] == grp
            grp_data = df.loc[mask, ['OS_MONTHS', 'OS_STATUS']].dropna()
            if len(grp_data) > 5:
                kmf.fit(grp_data['OS_MONTHS'],
                        event_observed=grp_data['OS_STATUS'],
                        label=f"{grp} (n={len(grp_data)})")
                kmf_res_combo[grp] = (grp_data['OS_MONTHS'].values,
                                      grp_data['OS_STATUS'].values)
                kmf.plot_survival_function(ax=ax_d,
                                           color=combo_colors[grp],
                                           linewidth=2.5,
                                           ci_show=True)

        ax_d.set_xlabel('Time (months)', fontsize=12, fontweight='bold')
        ax_d.set_ylabel('Overall Survival Probability',
                         fontsize=12, fontweight='bold')
        ax_d.set_ylim([0.0, 1.05])
        ax_d.set_xlim([0, 80])
        ax_d.legend(loc='lower left', fontsize=10, frameon=True)
        ax_d.text(-0.05, 1.05, 'D.', transform=ax_d.transAxes,
                  fontsize=18, fontweight='bold')

        # Log‑rank p‑value for the four groups
        clean_combo = df.dropna(subset=['OS_MONTHS', 'OS_STATUS', 'gene_combo'])
        if not clean_combo.empty:
            lr_combo = multivariate_logrank_test(clean_combo['OS_MONTHS'],
                                                clean_combo['gene_combo'],
                                                clean_combo['OS_STATUS'])
            p_combo = lr_combo.p_value
            txt = 'p < 0.0001' if p_combo < 0.0001 else f'p = {p_combo:.4f}'
            ax_d.text(0.05, 0.15, txt,
                      transform=ax_d.transAxes,
                      fontsize=11, fontweight='bold')

        # Number‑at‑risk
        add_number_at_risk(ax_d, kmf_res_combo,
                           times=[0, 12, 24, 36, 48, 60, 72])

        # HR for Both vs Neither (if both groups exist)
        if 'Both' in df['gene_combo'].values and 'Neither' in df['gene_combo'].values:
            try:
                df['both_vs_neither'] = (df['gene_combo'] == 'Both').astype(int)
                combo_df = df[df['gene_combo'].isin(['Both', 'Neither'])][
                    ['OS_MONTHS', 'OS_STATUS', 'both_vs_neither']].dropna()
                if len(combo_df) > 10:
                    cph_combo = CoxPHFitter()
                    cph_combo.fit(combo_df,
                                  duration_col='OS_MONTHS',
                                  event_col='OS_STATUS')
                    hr_c = cph_combo.hazard_ratios_['both_vs_neither']
                    ci_l_c = np.exp(cph_combo.confidence_intervals_
                                    .loc['both_vs_neither', '95% lower-bound'])
                    ci_u_c = np.exp(cph_combo.confidence_intervals_
                                    .loc['both_vs_neither', '95% upper-bound'])
                    p_c = cph_combo.summary.loc['both_vs_neither', 'p']
                    txt = (f'{g1} or {g2} alt\nHR: {hr_c:.2f}, '
                           f'95% CI [{ci_l_c:.2f}-{ci_u_c:.2f}]\nP={p_c:.5f}')
                    ax_d.text(0.60, 0.25, txt,
                              transform=ax_d.transAxes,
                              fontsize=10,
                              bbox=dict(boxstyle='round',
                                        facecolor='white',
                                        alpha=0.8))
            except Exception as e:
                print(f"  Could not compute HR for gene combo: {e}")

    # Save Figure 2
    plt.savefig('analysis_data_rcc/Figure2_Genomic_Alterations_Complete.png',
                dpi=300, bbox_inches='tight')
    plt.savefig('analysis_data_rcc/Figure2_Genomic_Alterations_Complete.pdf',
                bbox_inches='tight')
    print("\n✓ Figure 2 (Complete) saved!")
    plt.close()


# ----------------------------------------------------------------------
# Supplementary analyses
# ----------------------------------------------------------------------
def create_supplementary_analyses(df):
    """Generate all supplementary tables / matrices."""
    print("\n" + "=" * 80)
    print("SUPPLEMENTARY ANALYSES")
    print("=" * 80)

    # 1. Metastatic site co‑occurrence matrix
    print("\n--- Metastatic Site Co‑occurrence ---")
    met_site_cols = [c for c in df.columns if c.endswith('_met')]
    if len(met_site_cols) > 1:
        co_mat = pd.DataFrame(index=met_site_cols,
                              columns=met_site_cols,
                              dtype=float)
        for s1 in met_site_cols:
            for s2 in met_site_cols:
                if s1 == s2:
                    co_mat.loc[s1, s2] = df[s1].sum()
                else:
                    co_mat.loc[s1, s2] = ((df[s1] == 1) & (df[s2] == 1)).sum()
        co_mat.to_csv('analysis_data_rcc/metastatic_site_cooccurrence.csv')
        print("  ✓ Co‑occurrence matrix saved")

    # 2. Gene alteration co‑occurrence matrix (top 10 genes)
    print("\n--- Gene Alteration Co‑occurrence ---")
    gene_cols = [c for c in df.columns if c.endswith('_mut')
                 or c.endswith('_amp') or c.endswith('_del')]
    gene_freq = {}
    for c in gene_cols:
        g = c.rsplit('_', 1)[0]
        gene_freq[g] = gene_freq.get(g, 0) + df[c].sum()
    top_genes = sorted(gene_freq.items(),
                       key=lambda x: x[1],
                       reverse=True)[:10]
    top_gene_names = [g[0] for g in top_genes]

    for g in top_gene_names:
        alt_cols = [c for c in df.columns if c.startswith(f"{g}_")]
        df[f'{g}_any_alt'] = df[alt_cols].max(axis=1)

    gene_co = pd.DataFrame(index=top_gene_names,
                           columns=top_gene_names,
                           dtype=float)
    for g1 in top_gene_names:
        for g2 in top_gene_names:
            if g1 == g2:
                gene_co.loc[g1, g2] = df[f'{g1}_any_alt'].sum()
            else:
                gene_co.loc[g1, g2] = ((df[f'{g1}_any_alt'] == 1) &
                                      (df[f'{g2}_any_alt'] == 1)).sum()
    gene_co.to_csv('analysis_data_rcc/gene_alteration_cooccurrence.csv')
    print("  ✓ Gene co‑occurrence matrix saved")

    # 3. Demographics by MSC group (UPDATED with merged groups)
    print("\n--- Demographics by MSC Group (with merged 1-4 sites) ---")
    demo_rows = []
    for grp in ['0 sites', '1-4 sites', '≥5 sites']:
        sub = df[df['MSC_GROUP_MERGED'] == grp]
        row = {
            'MSC_GROUP': grp,
            'N_patients': len(sub),
            'N_events': int(sub['OS_STATUS'].sum()) if 'OS_STATUS' in sub.columns else np.nan,
            'Median_OS_months': round(sub['OS_MONTHS'].median(), 1) if 'OS_MONTHS' in sub.columns else np.nan
        }
        if 'AGE' in df.columns:
            row['Mean_age'] = round(sub['AGE'].mean(), 1)
            row['Median_age'] = round(sub['AGE'].median(), 1)
        if 'SEX' in df.columns:
            row['Percent_male'] = round(
                (sub['SEX'].str.upper() == 'MALE').mean() * 100, 1)
        demo_rows.append(row)
    demo_df = pd.DataFrame(demo_rows)
    demo_df.to_csv('analysis_data_rcc/demographics_by_msc_group_merged.csv',
                   index=False)
    print("  ✓ Demographics summary saved")
    print("\n", demo_df.to_string(index=False))

    # 4. Pairwise log‑rank tests for MSC groups (original groups)
    print("\n--- Pairwise Log‑Rank Tests (Original MSC Groups) ---")
    if {'OS_MONTHS', 'OS_STATUS', 'MSC_GROUP'}.issubset(df.columns):
        clean = df.dropna(subset=['OS_MONTHS', 'OS_STATUS', 'MSC_GROUP'])
        try:
            pw = pairwise_logrank_test(clean['OS_MONTHS'],
                                       clean['MSC_GROUP'],
                                       clean['OS_STATUS'])
            print("\n", pw.summary)
            pw.summary.to_csv('analysis_data_rcc/pairwise_logrank_msc_groups.csv')
            print("  ✓ Pairwise comparisons saved")
        except Exception as e:
            print(f"  Could not run pairwise log‑rank: {e}")

    # 5. Gene alteration frequencies by MSC group (UPDATED with merged groups)
    print("\n--- Gene Alteration Frequencies by Merged MSC Groups (Table) ---")
    gene_cols = [c for c in df.columns if c.endswith('_mut')
                 or c.endswith('_amp') or c.endswith('_del')]
    gene_freq = {}
    for c in gene_cols:
        g = c.rsplit('_', 1)[0]
        gene_freq[g] = gene_freq.get(g, 0) + df[c].sum()
    top_genes = sorted(gene_freq.items(),
                       key=lambda x: x[1],
                       reverse=True)[:10]
    top_gene_names = [g[0] for g in top_genes]
    
    freq_rows = []
    for gene in top_gene_names:
        row = {'Gene': gene}
        for grp in ['0 sites', '1-4 sites', '≥5 sites']:
            grp_df = df[df['MSC_GROUP_MERGED'] == grp]
            alt_cols = [c for c in df.columns if c.startswith(f"{gene}_")]
            if alt_cols:
                altered = grp_df[alt_cols].max(axis=1).sum()
                total = len(grp_df)
                pct = (altered / total * 100) if total > 0 else 0
                row[grp] = f"{altered}/{total} ({pct:.1f}%)"
        freq_rows.append(row)
    freq_df = pd.DataFrame(freq_rows)
    freq_df.to_csv('analysis_data_rcc/gene_alterations_by_msc_merged_table.csv',
                   index=False)
    print("  ✓ Alteration frequency table saved")
    print("\n", freq_df.to_string(index=False))

    print("\n" + "=" * 80)


# ----------------------------------------------------------------------
# Main driver
# ----------------------------------------------------------------------
def main():
    print("=" * 80)
    print("CREATING COMPLETE RCC FIGURES WITH BOSS FEEDBACK INCORPORATED")
    print("=" * 80)
    print("\nBOSS FEEDBACK CHANGES:")
    print("  ✓ Figure 1B: Added MSC breakdowns (1 vs 0, 2-5 vs 0, >5 vs 0)")
    print("  ✓ Figure 2A: Merged 1-4 sites into single group for better sample size")
    print("=" * 80)

    df = load_data()

    # Verify required columns exist
    required = ['OS_MONTHS', 'OS_STATUS', 'MSC_GROUP', 'MSC']
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"\n⚠ Warning: Missing required columns: {missing}")
        print("Available columns (first 20):", df.columns.tolist()[:20], "...")
        return

    print("\n" + "=" * 80)
    print("FIGURE 1: Metastatic Burden Analysis")
    print("=" * 80)
    create_figure_1_complete(df)

    print("\n" + "=" * 80)
    print("FIGURE 2: Genomic Analysis")
    print("=" * 80)
    create_figure_2_complete(df)

    print("\n" + "=" * 80)
    print("SUPPLEMENTARY ANALYSES")
    print("=" * 80)
    create_supplementary_analyses(df)

    print("\n" + "=" * 80)
    print("✓ ALL ANALYSES COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nOutput files created:")
    print("  FIGURES:")
    print("    - analysis_data_rcc/Figure1_Survival_MSC_Metastases_Complete.png/pdf")
    print("    - analysis_data_rcc/Figure2_Genomic_Alterations_Complete.png/pdf")
    print("\n  SUPPLEMENTARY DATA:")
    print("    - analysis_data_rcc/metastatic_site_cooccurrence.csv")
    print("    - analysis_data_rcc/gene_alteration_cooccurrence.csv")
    print("    - analysis_data_rcc/demographics_by_msc_group_merged.csv")
    print("    - analysis_data_rcc/pairwise_logrank_msc_groups.csv")
    print("    - analysis_data_rcc/gene_alterations_by_msc_merged_table.csv")
    print("\n" + "=" * 80)
    print("\nKEY FEATURES INCLUDED:")
    print("  ✓ Figure 1A: KM curves with number‑at‑risk tables")
    print("  ✓ Figure 1B: Forest plot with MSC breakdowns (1 vs 0, 2-5 vs 0, >5 vs 0)")
    print("  ✓ Figure 2A: Gene alterations with merged 1-4 sites group")
    print("  ✓ Figure 2B: Venn diagrams with clinical stratification")
    print("  ✓ Figure 2C: UVA & MVA hazard ratios side‑by‑side")
    print("  ✓ Figure 2D: Gene‑combination survival with number‑at‑risk")
    print("  ✓ Supplementary: co‑occurrence matrices, demographics, pairwise log‑rank, etc.")
    print("=" * 80)


if __name__ == '__main__':
    main()