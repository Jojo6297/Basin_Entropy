import pandas as pd
import numpy as np
import os
from collections import Counter
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from glob import glob
from tqdm import tqdm
import seaborn as sns
from matplotlib.patches import Patch
from scipy.stats import pearsonr, spearmanr
 
# Parent directory
# For .py
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from config import BioTime_DIR
from functions.function_utils import BaseFunctions, ExtraFunctions
from functions.diversity_metrics import DiversityMetricsCalculator

# Import functions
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
    'entropy_norm': ['true', 'false']
}

# Should basin entropy measure be normalized or not?
entropy_norm = sys.argv[1] # true, false

for arg, val in zip(['entropy_norm'], [entropy_norm]):
    if val not in valid[arg]:
        raise ValueError(f"Invalid {arg}='{val}'. Choose from: {valid[arg]}")
    
entropy_norm = entropy_norm == 'true'

DATA_DIR = BioTime_DIR / "data"
RESULTS_DIR = BioTime_DIR / "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Metadata download and select studies from log treatments
df = pd.read_csv(DATA_DIR / "biotime_v2_metadata_2025.csv")
studies = df.loc[df['TREATMENT'] == 'logged, unlogged', 'STUDY_ID']

# To see the data
#df.loc[df['TREATMENT'] == 'logged, unlogged',['STUDY_ID','HABITAT', 'TAXA', 'ORGANISMS', 'SUMMARY_METHODS', 'ABUNDANCE_TYPE', 'SAMPLE_DESC_NAME']]

# Import all raw data
raw_df = pd.read_csv(DATA_DIR / "biotime_v2_rawdata_2025.csv")

# Create abundance dataframe for log unlog cases with enough samples
study_dfs = {}
for study_id in studies:
    study_df = raw_df[raw_df['STUDY_ID'] == study_id]

    taxa_matrix = study_df.pivot_table(index=["valid_name"]
                                       , columns="SAMPLE_DESC"
                                       , values="ABUNDANCE"
                                       , aggfunc="sum"
                                       , fill_value=0
                                       )

    if taxa_matrix.shape[0] < taxa_matrix.shape[1]/2:
        print(taxa_matrix.shape)
        study_dfs[f'{study_id}'] = taxa_matrix

abund_dfs = {}
for k,st_df in study_dfs.items():
    logged = st_df[[i for i in st_df.columns if i.startswith('logged')]]
    unlogged = st_df[[i for i in st_df.columns if i.startswith('unlogged')]]

    logged = logged.loc[logged.sum(axis=1) > 0, logged.sum(axis=0) > 0]
    unlogged = unlogged.loc[unlogged.sum(axis=1) > 0, unlogged.sum(axis=0) > 0]

    if logged.shape[0] > 5 and logged.shape[1] > 30 and unlogged.shape[0] > 5 and unlogged.shape[1] > 30:
        abund_dfs[f'logged_{k}'] = logged
        abund_dfs[f'unlogged_{k}'] = unlogged


# Downsample all to minimum sample size
rand_num = min([v.shape[1] for k,v in abund_dfs.items()])
rand_abund_dfs = {}
for name,df_temp in abund_dfs.items():
    rng = np.random.default_rng(42)
    rand_k = rng.choice(df_temp.shape[1], size=rand_num, replace=False)    
    df_temp = df_temp[df_temp.columns[rand_k]].dropna(axis = 0, how='all')
    rand_abund_dfs[name] = df_temp


# Create dict of all diversity metrics and basin entropy
logunlog_dict = {}
for name,rand_df_temp in tqdm(rand_abund_dfs.items()):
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

    logunlog_dict[name] = diversity_dict


# Output resulting dataframe
main_df = pd.DataFrame(logunlog_dict).T
main_df.to_csv(RESULTS_DIR / f"AllDiversities__entropynormed.{entropy_norm}.csv")


# Plot 1
groups = ['logged', 'unlogged']
logged_groups = {k: set([i for i in main_df.index if i.startswith(k)]) for k in groups}

paired = plt.get_cmap("Paired").colors
light_colors = paired[0::2]
dark_colors = paired[1::2]

logs = list(logged_groups.keys())

log_colors = dict(
    zip(logs, dark_colors[:len(logged_groups)])
)

n_logs = len(logs)

# Min-max normalize each column
df_norm = (main_df - main_df.min()) / (main_df.max() - main_df.min())

# Add log column
def get_log(site):
    for log, sites in logged_groups.items():
        if site in sites:
            return log
    return 'Unknown'

df_norm['Un/Logged'] = [get_log(i) for i in df_norm.index]

# Melt to long format for seaborn
df_long = df_norm.melt(id_vars='Un/Logged', var_name='Metric', value_name='Value')

fig, ax = plt.subplots(figsize=(16, 5.5))

ax = sns.boxplot(data=df_long, x='Metric', y='Value', hue='Un/Logged',
                palette=log_colors, linewidth=1.5, fill=False, gap=.22,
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
ax.legend(title='Un/Logged', bbox_to_anchor=(1, 1), loc='upper left', fontsize=10)

plt.savefig(RESULTS_DIR / f"Box_entropynormed.{entropy_norm}.png", dpi = 300, bbox_inches='tight')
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
Corr.to_csv(RESULTS_DIR / f"CorrMetrics_entropynormed.{entropy_norm}.csv")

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
plt.savefig(RESULTS_DIR / f"Corr_entropynormed.{entropy_norm}.png", dpi = 300, bbox_inches='tight')
plt.close()