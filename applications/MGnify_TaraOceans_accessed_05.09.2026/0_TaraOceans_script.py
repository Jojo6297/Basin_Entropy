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
from collections import Counter
import copy

# Parent directory
# .ipynb
#ROOT = Path(os.getcwd()).resolve().parent.parent
# .py
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from config import TaraOcean_DIR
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

valid = {
    'entropy_norm': ['true', 'false'],
    'superkingdom': ['Bacteria', 'Archaea']
}

# Select the number of bootstrapping Reps
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100

# select superkingdom
superkingdom = sys.argv[2] if len(sys.argv) > 2 else 'Bacteria'

# Should basin entropy measure be normalized or not?
entropy_norm = sys.argv[3] if len(sys.argv) > 3 else 'false' # true, false


for arg, val in zip(['superkingdom', 'entropy_norm'], [superkingdom, entropy_norm]):
    if val not in valid[arg]:
        raise ValueError(f"Invalid {arg}='{val}'. Choose from: {valid[arg]}")
entropy_norm = entropy_norm == 'true'

species_filter_num = 5

DATA_DIR = TaraOcean_DIR / "data"
RESULTS_DIR = TaraOcean_DIR / "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def parse_tara_sample_title(title):
    result = {}

    # Station
    station = re.search(r'Z_(\w+)_(?:EVENT|Combined)', title)
    result['station'] = station.group(1) if station else None

    # Event type
    if 'EVENT_CONTROL' in title:
        result['event_type'] = 'CONTROL'
    elif 'CAST' in title:
        result['event_type'] = 'CAST'
    else:
        event = re.search(r'EVENT_(PUMP|NET)', title)
        result['event_type'] = event.group(1) if event else None

    # Depth
    depth = re.search(r'\((\d+(?:-\d+)?)\s*m\)', title)
    result['depth'] = int(depth.group(1).split('-')[0]) if depth else None

    # Layer from depth
    d = result['depth']
    if d is None:
        result['layer'] = None
    elif d <= 15:
        result['layer'] = 'SRF'
    elif d <= 250:
        result['layer'] = 'DCM'
    else:
        result['layer'] = 'MESO'

    # Size fraction
    size = re.search(r'_((?:W|N|G)[\d.]+-(?:[\d.]+|>))_', title)
    result['size_fraction'] = size.group(1) if size else None

    return result


# Load metadata
metadata = pd.read_csv(DATA_DIR / "filereport_read_run_ERP006157.tsv", sep ='\t')
metadata = metadata[['run_accession', 'sample_alias', 'sample_accession', 'secondary_sample_accession', 'sample_title']]

# Apply parsing to metadata
parsed = metadata['sample_title'].apply(parse_tara_sample_title)
parsed_df = pd.DataFrame(parsed.tolist(), index=metadata.index)

# Add parsed columns to metadata and filter
metadata = pd.concat([metadata, parsed_df], axis=1)
metadata = metadata.loc[(metadata['size_fraction'].str.startswith('W')), :]

layers = ['SRF', 'DCM', 'MESO']
# Separate run accessions for samples from each layer
layer_accessions = {layer__:metadata.loc[metadata['layer'] == layer__,'run_accession'].to_list() for layer__ in layers}


# Load abundance data
df = pd.read_table(DATA_DIR / 'phylum_taxonomy_abundances_SSU_v5.0.tsv', sep='\t')
df = df.loc[df['superkingdom'] == superkingdom, df.columns[2:]]
df.set_index('phylum', inplace=True, drop = True)
df = df.loc[:,df.sum(axis=0) > 10]
df = df.loc[df.sum(axis=1) > species_filter_num,:]

abund_dfs = {k:df[[i for i in df.columns if i.split('_')[0] in v]] for k,v in layer_accessions.items()}
abund_dfs = {k1:v1.loc[v1.sum(axis=1) > 0,:] for k1,v1 in abund_dfs.items()}


## Downsample and create reps
rand_num = 100
rand_abund_dfs = {}
for name,df_temp in abund_dfs.items():
    seed_abund_dfs = []
    for seed_num in range(reps):
        seed = 42 + seed_num*(107)
        rng = np.random.default_rng(seed)
        rand_k = rng.choice(df_temp.shape[1], size=rand_num, replace=False)    
        df_sub = df_temp[df_temp.columns[rand_k]]
        df_sub = df_sub.loc[df_sub.sum(axis=1) > 0, :]
        seed_abund_dfs.append(df_sub)

    rand_abund_dfs[name] = seed_abund_dfs


layers_dict = {}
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

        layers_dict[f'{name}_Rep{n+1}'] = diversity_dict

main_df = pd.DataFrame(layers_dict).T
main_df.to_csv(RESULTS_DIR / f"AllDiversities_{superkingdom}_entropynormed.{entropy_norm}_reps.{reps}.csv")


## Plot 1
layer_groups = {k:set([f'{k}_Rep{n+1}' for n in range(reps)]) for k in layers}

paired = plt.get_cmap("Paired").colors
light_colors = paired[0::2]
dark_colors = paired[1::2]

l_groups = list(layer_groups.keys())

phase_colors = dict(
    zip(l_groups, dark_colors[:len(layer_groups)])
)

n_l_groups = len(l_groups)

# Min-max normalize each column
df_norm = (main_df - main_df.min()) / (main_df.max() - main_df.min())

# Add phase column
def get_phase(site):
    for phase, sites in layer_groups.items():
        if site in sites:
            return phase
    return 'Unknown'

df_norm['Layer'] = [get_phase(i) for i in df_norm.index]

# Melt to long format for seaborn
df_long = df_norm.melt(id_vars='Layer', var_name='Metric', value_name='Value')

# Plot
fig, ax = plt.subplots(figsize=(16, 5.5))

ax = sns.boxplot(data=df_long, x='Metric', y='Value', hue='Layer',
                palette=phase_colors, linewidth=1.5, fill=False, gap=.22,
                flierprops={"marker": "o"},
                medianprops={"linewidth": 3}
                )

ax.axvline(0.5, color=".3", dashes=(2, 2))
ax.axvline(3.5, color=".3", dashes=(2, 2))
ax.axvline(6.5, color=".3", dashes=(2, 2))
ax.axvline(8.5, color=".3", dashes=(2, 2))

ax.set_xlabel('Diversity metrics', fontsize=12)
ax.set_ylabel('Min-Max normalized value', fontsize=12)
ax.set_xticks(range(12))
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='center', fontsize=10)
ax.legend(title='Ocean layer', bbox_to_anchor=(1, 1), loc='upper left', fontsize=10)

plt.savefig(RESULTS_DIR / f"Box_{superkingdom}_entropynormed.{entropy_norm}_reps.{reps}.png", dpi = 300, bbox_inches='tight')
plt.close()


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
Corr.to_csv(RESULTS_DIR / f"CorrMetrics_{superkingdom}_entropynormed.{entropy_norm}_reps.{reps}.csv")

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
plt.savefig(RESULTS_DIR / f"Corr_{superkingdom}_entropynormed.{entropy_norm}_reps.{reps}.png", dpi = 300, bbox_inches='tight')
plt.close()