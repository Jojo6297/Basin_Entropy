import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import sys
from pathlib import Path
import seaborn as sns
import re
from matplotlib.patches import Patch
from scipy.stats import pearsonr, spearmanr

import matplotlib.lines as mlines

# Parent directory
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from config import Antibiotics_DIR
from functions.function_utils import BaseFunctions, ExtraFunctions
from functions.diversity_metrics import DiversityMetricsCalculator

bf_ = BaseFunctions(n_species=None, tot_edges=None)
ef_ = ExtraFunctions()
dmc_ = DiversityMetricsCalculator()

all_metrics = ["Basin_entropy"
              , "Alpha_q0", "Alpha_q1", "Alpha_q2"
              , "Gamma_q0", "Gamma_q1", "Gamma_q2"
              , "Beta_Jost_q1", "Beta_Whittaker_q0"
              , "Baselga_bSOR", "Baselga_bSIM", "Baselga_bNES"
              ]
taxa_list = ["kingdom","phylum","class","order","family","genus","species"]

valid = {
    'taxa':         taxa_list,
    'entropy_norm': ['true', 'false']
}

# Select a taxa (entropy works the best for higher-mid levels: phylum)
taxa = sys.argv[1] #'phylum', 'class'

# Select the number of bootstrapping Reps
reps = int(sys.argv[2]) # 5, 10

# Should basin entropy measure be normalized or not?
entropy_norm = sys.argv[3] # true, false

for arg, val in zip(['taxa', 'entropy_norm'], [taxa, entropy_norm]):
    if val not in valid[arg]:
        raise ValueError(f"Invalid {arg}='{val}'. Choose from: {valid[arg]}")
entropy_norm = entropy_norm == 'true'

species_filter_num = 5

DATA_DIR = Antibiotics_DIR / "data"
RESULTS_DIR = Antibiotics_DIR / "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


## FUNCTIONS (specific to this script)
# 1. Create consistent sample_id from run_alias
# removes .fastq, extra pool info in alias, standardizes
def clean_run_alias(alias):
    """
    '166A.fastq'                    -> '166A'
    'FMT.0035A..pool570.fastq'      -> 'FMT.0035A'
    'FMT.0035A.fastq'               -> 'FMT.0035A'
    '876A..pool466.fastq'           -> '876A'
    'FMT_0035A_IGO_..._R1...'       -> 'FMT.0035A'  (WGS naming)
    """
    alias = str(alias)
    # Handle WGS format: FMT_0035A_IGO_... -> FMT.0035A
    wgs_match = re.match(r'FMT_(\d+)([A-Z]+)_', alias)
    if wgs_match:
        return f"FMT.{wgs_match.group(1)}{wgs_match.group(2)}"
    # Remove .fastq and .gz
    alias = re.sub(r'\.fastq.*$', '', alias)
    alias = re.sub(r'\.gz$', '', alias)
    # Remove trailing ..poolXXX part
    alias = re.sub(r'\.\.(pool.+)$', '', alias)
    return alias.strip()

# 2. Create consistent pool_id (strip suffixes)
# pool219.krista.gn.bmt -> pool219, pool645.FMT -> pool645, pool643.Hiseq -> pool643
def clean_pool(pool):
    pool = str(pool)
    # Extract just the pool number
    match = re.match(r'(pool\d+)', pool)
    return match.group(1) if match else pool

# 3. Parse abundance column names -> sample_id + pool
def parse_abd_col(col):
    """
    '1001..pool535'      -> sample_id='1001',   pool='pool535'
    'FMT.0035A..pool570' -> sample_id='FMT.0035A', pool='pool570'
    '166A..pool540'      -> sample_id='166A',   pool='pool540'
    """
    parts = col.split('..')
    sample_id = parts[0]
    pool = parts[1] if len(parts) > 1 else ''
    pool_clean = re.match(r'(pool\d+)', pool)
    pool_clean = pool_clean.group(1) if pool_clean else pool
    return sample_id, pool_clean

# 4. Build mapping from abundance columns to metadata
def build_mapping(abd_columns, meta, prefer_library='AMPLICON'):
    """
    prefer_library: 'AMPLICON' or 'WGS' — used to break ties when 
                    same sample exists in both sequencing types
    """
    mapping = []
    
    for col in abd_columns:
        sample_id, pool = parse_abd_col(col)
        
        # Match on sample_id AND pool
        match = meta[
            (meta['sample_id'] == sample_id) &
            (meta['pool_clean'] == pool)
        ]
        
        if len(match) == 0:
            # Pool not in metadata — skip
            mapping.append({
                'abd_col':    col,
                'sample_id':  sample_id,
                'pool':       pool,
                'match_status': 'unmatched_pool'
            })
            
        elif len(match) == 1:
            # Clean single match
            row = match.iloc[0]
            mapping.append({
                'abd_col':          col,
                'sample_id':        sample_id,
                'pool':             pool,
                'run_accession':    row['run_accession'],
                'patientID':        row['patientID'],
                'day':              row['day'],
                'sampletype':       row['sampletype'],
                'library_strategy': row['library_strategy'],
                'instrument':       row['instrument'],
                'match_status':     'matched'
            })
            
        else:
            # Multiple matches — all are WGS+AMPLICON duplicates
            # Prefer the specified library type
            preferred = match[match['library_strategy'] == prefer_library]
            if len(preferred) == 0:
                preferred = match  # fallback to first if preferred not found
            row = preferred.iloc[0]
            mapping.append({
                'abd_col':          col,
                'sample_id':        sample_id,
                'pool':             pool,
                'run_accession':    row['run_accession'],
                'patientID':        row['patientID'],
                'day':              row['day'],
                'sampletype':       row['sampletype'],
                'library_strategy': row['library_strategy'],
                'instrument':       row['instrument'],
                'match_status':     'matched_preferred'
            })

    df = pd.DataFrame(mapping)
    df['group'] = df.apply(assign_group, axis=1)
    return df

# 5. Assign biological groups based on paper logic
def assign_group(row):
    day    = row['day']
    is_fmt = str(row['sample_id']).startswith('FMT.')

    if pd.isna(day):
        return 'unknown'

    elif day < -10:
        return 'Healthy Baseline'      # day -25 to -10: true healthy baseline
                                       # paper: samples collected before conditioning

    elif -10 <= day < 0:
        return 'Conditioning'          # day -10 to 0: chemo/radiation begins
                                       # paper's mixed-effects model defines this explicitly

    elif 0 <= day < 50:
        return 'Post-HSCT Disruption'  # day 0 to ~50: disruption phase
                                       # paper: nadir ~day+5, low diversity persists ~6 weeks
                                       # both FMT and observational identical here biologically

    elif day >= 50 and is_fmt:
        return 'FMT Recovery'          # paper: recovery starts ~day+50
                                       # FMT patients show restored diversity + composition

    elif day >= 50 and not is_fmt:
        return 'Natural Recovery'      # paper: rarely reaches pre-HSCT levels by day+100
                                       # spontaneous recovery without intervention


# Load metadata
metadata = pd.read_csv(DATA_DIR / "PRJNA491657_metadata.csv", sep =',')
cols_to_keep = ['run_accession', 'sample_accession', 'run_alias', 'pool', 'patientID', 'day', 'sampletype', 'library_strategy', 'instrument']
meta = metadata[cols_to_keep]


# 1. Create consistent sample_id from run_alias : removes .fastq, extra pool info in alias, standardizes
meta['sample_id'] = meta['run_alias'].apply(clean_run_alias)
# 2. Create consistent pool_id (strip suffixes): pool219.krista.gn.bmt -> pool219, pool645.FMT -> pool645, pool643.Hiseq -> pool643
meta['pool_clean'] = meta['pool'].apply(clean_pool)


# Load abundance dataframe
abd = pd.read_table(DATA_DIR / "otu_counts.tsv", sep = '\t', low_memory=False, index_col=0)
taxa_df = pd.read_table(DATA_DIR / "taxonomy.tsv", sep = '\t', low_memory=False, index_col=0)

abund_df = pd.merge(left=taxa_df[taxa], right=abd, how='left', left_on=taxa_df.index, right_on=abd.index)
del abund_df['key_0']
abund_df = abund_df.groupby(by=abund_df[taxa]).sum()
abund_df = abund_df.loc[abund_df.sum(axis=1) > species_filter_num, abund_df.sum(axis=0) > 0]
abd_columns = abund_df.columns.tolist()


# Build mapping
mapping_df = build_mapping(abd_columns, meta, prefer_library='AMPLICON')
mapping_df['group'] = mapping_df.apply(assign_group, axis=1)

# Check match quality
#print(mapping_df['match_status'].value_counts())
#print(mapping_df['group'].value_counts())
# Keep only matched samples
matched_df = mapping_df[mapping_df['match_status'].isin(['matched', 'matched_preferred'])]

# Filter abundance matrix to matched samples only
abd_matched = abund_df[matched_df['abd_col'].tolist()]


#groups = set(matched_df['group'])
# Ordered
groups = ['Healthy Baseline', 'Conditioning', 'Post-HSCT Disruption', 'FMT Recovery', 'Natural Recovery']
groupspecific_sampleIDs = {i:matched_df.loc[matched_df['group'] == i,'abd_col'].tolist() for i in groups}
abund_dfs = {k:abd_matched[v].loc[abd_matched.sum(axis=1) > 2, abd_matched.sum(axis=0) > 0] for k,v in groupspecific_sampleIDs.items()} #
abund_dfs = {k:v for k,v in abund_dfs.items() if v.shape[1] >= 30}

## Downsample and create reps
rand_num = 30 #min([v.shape[1] for k,v in abund_dfs.items()])
rand_abund_dfs = {}
for name,df_temp in abund_dfs.items():
    seed_abund_dfs = []
    for seed_num in range(reps):
        seed = 42 + seed_num*(1009)
        rng = np.random.default_rng(seed)
        rand_k = rng.choice(df_temp.shape[1], size=rand_num, replace=False)    
        df_sub = df_temp[df_temp.columns[rand_k]]
        df_sub = df_sub.loc[df_sub.sum(axis=1) > 0, :]
        seed_abund_dfs.append(df_sub)

    rand_abund_dfs[name] = seed_abund_dfs


Treatment_phase_dict = {}
for name,rand_dfs_list in rand_abund_dfs.items():

    for n, rand_df_temp in enumerate(rand_dfs_list):
        diversity_dict = {}
        # Basin entropy
        abund_df_temp = ef_.binarize_df(rand_df_temp)
        rand_attr_list = [tuple(abund_df_temp[col]) for col in abund_df_temp.columns]
        if entropy_norm:
            diversity_dict["Basin_entropy"] = bf_.calculate_basin_entropy_normalized(rand_attr_list)
        else:
            diversity_dict["Basin_entropy"] = bf_.calculate_basin_entropy(rand_attr_list)

        # Diversity metrics
        alpha_df = dmc_.alpha_per_sample(rand_df_temp)
        diversity_dict["Alpha_q0"] = round(alpha_df["q0D_richness"].mean(), 6)
        diversity_dict["Alpha_q1"] = round(alpha_df["q1D_shannon_eff"].mean(), 6)
        diversity_dict["Alpha_q2"] = round(alpha_df["q2D_simpson_eff"].mean(), 6)

        gamma = dmc_.gamma_diversity(rand_df_temp)
        diversity_dict["Gamma_q0"] = int(gamma["gamma_q0"])
        diversity_dict["Gamma_q1"] = round(gamma["gamma_q1"], 6)
        diversity_dict["Gamma_q2"] = round(gamma["gamma_q2"], 6)

        diversity_dict["Beta_Jost_q1"] = round(dmc_.jost_beta(rand_df_temp, q=1), 6)
        diversity_dict["Beta_Whittaker_q0"] = round(dmc_.whittaker_beta(rand_df_temp), 6)

        baselga  = dmc_.baselga_multisite_fast(rand_df_temp)
        diversity_dict["Baselga_bSOR"] = baselga["bSOR"]
        diversity_dict["Baselga_bSIM"] = baselga["bSIM"]
        diversity_dict["Baselga_bNES"] = baselga["bNES"]

        Treatment_phase_dict[f'{name}_Rep{n+1}'] = diversity_dict

main_df = pd.DataFrame(Treatment_phase_dict).T
main_df.to_csv(RESULTS_DIR / f"AllDiversities_entropynormed.{entropy_norm}_taxa.{taxa}_reps.{reps}.csv")

# Plot 1 (lines)
Treatment_groups = {k: set([f'{k}_Rep{n+1}' for n in range(reps)]) for k in groups}

paired = plt.get_cmap("Paired").colors
dark_colors = paired[1::2]
phase_colors = dict(zip(groups, dark_colors[:len(groups)]))

# Min-max normalize
df_norm = (main_df - main_df.min()) / (main_df.max() - main_df.min())

def get_phase(site):
    for phase, sites in Treatment_groups.items():
        if site in sites:
            return phase
    return 'Unknown'

df_norm['Phase'] = [get_phase(i) for i in df_norm.index]

# Compute mean per phase per metric
phase_means = df_norm.groupby('Phase').mean()
phase_means = phase_means.loc[groups]  # enforce biological order

# Metric groups
metric_groups = {
    'Basin entropy':    ['Basin_entropy'],
    'Alpha diversity':  ['Alpha_q0', 'Alpha_q1', 'Alpha_q2'],
    'Gamma diversity':  ['Gamma_q0', 'Gamma_q1', 'Gamma_q2'],
    'Beta diversity':   ['Beta_Jost_q1', 'Beta_Whittaker_q0'],
    'Baselga':          ['Baselga_bSOR', 'Baselga_bSIM', 'Baselga_bNES'],
}

metric_labels = {
    'Basin_entropy': 'Basin entropy',
    'Alpha_q0': 'q0', 'Alpha_q1': 'q1', 'Alpha_q2': 'q2',
    'Gamma_q0': 'q0', 'Gamma_q1': 'q1', 'Gamma_q2': 'q2',
    'Beta_Jost_q1': 'Jost q1', 'Beta_Whittaker_q0': 'Whittaker q0',
    'Baselga_bSOR': 'bSOR', 'Baselga_bSIM': 'bSIM', 'Baselga_bNES': 'bNES',
}

x = np.arange(len(groups))
fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharey=False)

for ax, (panel_name, metrics) in zip(axes, metric_groups.items()):
    for metric in metrics:
        means = phase_means[metric].values
        ax.plot(x, means,
                color='black' if len(metrics) == 1 else None,
                marker='o', markersize=5, linewidth=1.8,
                label=metric_labels[metric], zorder=3)
        
        line_color = ax.lines[-1].get_color() if len(metrics) > 1 else 'black'
        
        for pi, phase in enumerate(groups):
            rep_vals = df_norm.loc[df_norm['Phase'] == phase, metric].values
            ax.scatter(
                np.full(len(rep_vals), pi), rep_vals,
                color=line_color, alpha=0.3, s=18, zorder=2
            )

    ax.set_title(panel_name, fontsize=11, fontweight='normal', pad=6)
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace(' ', '\n') for g in groups], fontsize=7.5)
    ax.set_ylabel('Min-Max normalized value' if ax == axes[0] else '', fontsize=9)
    ax.tick_params(axis='y', labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linewidth=0.5, alpha=0.4)

    if len(metrics) > 1:
        ax.legend(fontsize=8, frameon=False, loc='upper right')

'''# Shared phase color legend at bottom
handles = [mlines.Line2D([], [], color=phase_colors[g], marker='o',
           markersize=6, linewidth=0, label=g) for g in groups]
fig.legend(handles=handles, title='Treatment phase', loc='lower center',
           ncol=5, fontsize=9, title_fontsize=9,
           bbox_to_anchor=(0.5, -0.08), frameon=False)'''

plt.suptitle(f'Diversity trajectories across treatment phases - {taxa} level',
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f"Lines_entropynormed.{entropy_norm}_taxa.{taxa}_reps.{reps}.png",
            dpi=300, bbox_inches='tight')
plt.close()


'''## Plot 1
Treatment_groups = {k:set([f'{k}_Rep{n+1}' for n in range(reps)]) for k in groups}

paired = plt.get_cmap("Paired").colors
light_colors = paired[0::2]
dark_colors = paired[1::2]

phases = list(Treatment_groups.keys())

phase_colors = dict(
    zip(phases, dark_colors[:len(Treatment_groups)])
)

n_phases = len(phases)

# Min-max normalize each column
df_norm = (main_df - main_df.min()) / (main_df.max() - main_df.min())

# Add phase column
def get_phase(site):
    for phase, sites in Treatment_groups.items():
        if site in sites:
            return phase
    return 'Unknown'

df_norm['Phase'] = [get_phase(i) for i in df_norm.index]

# Melt to long format for seaborn
df_long = df_norm.melt(id_vars='Phase', var_name='Metric', value_name='Value')

# Plot
fig, ax = plt.subplots(figsize=(16, 5.5))

ax = sns.boxplot(data=df_long, x='Metric', y='Value', hue='Phase',
                palette=phase_colors, linewidth=1.5, fill=False, gap=.22,
                flierprops={"marker": "o"},
                )

ax.axvline(0.5, color=".3", dashes=(2, 2))
ax.axvline(3.5, color=".3", dashes=(2, 2))
ax.axvline(6.5, color=".3", dashes=(2, 2))
ax.axvline(8.5, color=".3", dashes=(2, 2))

ax.set_xlabel('Diversity metrics', fontsize=12)
ax.set_ylabel('Min-Max normalized value', fontsize=12)
ax.set_xticks(range(12))
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='center', fontsize=10)
ax.legend(title='Treatment phase', bbox_to_anchor=(1, 1), loc='upper left', fontsize=10)

plt.savefig(RESULTS_DIR / f"Box_entropynormed.{entropy_norm}_taxa.{taxa}_reps.{reps}.png", dpi = 300, bbox_inches='tight')
plt.close()'''


## Plot 2
cols = main_df.columns
corr = pd.DataFrame(np.nan, index=cols, columns=cols)
pval = pd.DataFrame(np.nan, index=cols, columns=cols)

for i, col1 in enumerate(cols):
    for j, col2 in enumerate(cols):
        if i > j:
            x = main_df[col1]
            y = main_df[col2]
            valid = x.notna() & y.notna()
            r, p = pearsonr(x[valid], y[valid])

            corr.loc[col1, col2] = r
            pval.loc[col1, col2] = p

# Keep only significant correlations
Corr = corr.where(pval < 0.05)
Corr.to_csv(RESULTS_DIR / f"CorrMetrics_entropynormed.{entropy_norm}_taxa.{taxa}_reps.{reps}.csv")

upper = np.triu(np.ones_like(corr, dtype=bool))
nonsig = corr.notna() & pval.ge(0.05) & ~upper

fig, ax = plt.subplots(figsize=(7.5, 6))

# Main heatmap: significant correlations only
sns.heatmap(Corr, cmap='coolwarm_r', center=0, vmin=-1, vmax=1,
            annot=True, fmt='.2f', annot_kws={'fontsize':9.5}, mask=upper, ax=ax, cbar=True )#, cbar_kws={'aspect':20}

# Overlay non-significant lower-triangle cells in light grey
sns.heatmap(corr.where(nonsig), cmap=['whitesmoke'], cbar=False,
            annot=False, mask=~nonsig, ax=ax)

ax.legend(
    handles=[Patch(facecolor='whitesmoke', edgecolor='lightgrey',
                   label='Not significant')],
    loc='upper right',
    frameon=False
)
plt.savefig(RESULTS_DIR / f"Corr_entropynormed.{entropy_norm}_taxa.{taxa}_reps.{reps}.png", dpi = 300, bbox_inches='tight')
plt.close()