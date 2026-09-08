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
# .py
ROOT = Path(__file__).resolve().parent.parent.parent
# .ipynb
#ROOT = Path(os.getcwd()).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import MICROBIOMEDB_DIR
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

taxa_dict = {"kingdom": "EUPATH_0009251"
            , "phylum": "EUPATH_0009252"
            , "class": "EUPATH_0009253" 
            , "order": "EUPATH_0009254"
            , "family": "EUPATH_0009255"
            , "genus": "EUPATH_0009256" 
            , "species": "EUPATH_0009257"}

valid = {
    'Dataset':      ['HMP_WGS', 'HMP_V13', 'HMP_V35'],
    'taxa':         list(taxa_dict.keys()),
    'entropy_norm': ['true', 'false']
}

# Specify dataset
Dataset = sys.argv[1] if len(sys.argv) > 1 else 'HMP_V13' #'HMP_WGS', 'HMP_V13', 'HMP_V35'

# Select the number of bootstrapping Reps
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100

# Should basin entropy measure be normalized or not?
entropy_norm = sys.argv[3] if len(sys.argv) > 3 else 'false' # true, false

# Select a taxa (entropy works the best for higher-mid levels: phylum)
taxa = sys.argv[4] if len(sys.argv) > 4 else 'phylum' #'phylum', 'class'

for arg, val in zip(['Dataset', 'taxa', 'entropy_norm'], [Dataset, taxa, entropy_norm]):
    if val not in valid[arg]:
        raise ValueError(f"Invalid {arg}='{val}'. Choose from: {valid[arg]}")
    
entropy_norm = entropy_norm == 'true'

print(f"Performing the experiments on study: {Dataset}.")

DATA_DIR = MICROBIOMEDB_DIR / "data" / Dataset
RESULTS_DIR = MICROBIOMEDB_DIR / "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# Import data
abund_import = pd.read_table(list(DATA_DIR.glob("*_assay.txt"))[0], sep = '\t', low_memory=False)
metadata = pd.read_table(list(DATA_DIR.glob("*_Sample_subsettedData.txt"))[0], sep = '\t')

abund_df = abund_import.copy(deep=True)
taxa_cols = [i for i in abund_df.columns if '_'.join(i.split('[')[-1].split('_')[:2]) == taxa_dict[taxa]]
abund_df = abund_df[['Sample_Id'] + taxa_cols]
abund_df.set_index('Sample_Id', inplace=True, drop=True)
abund_df.index.name = "Sample_ID"
abund_df = abund_df.dropna(axis=1, how='all', inplace=False)
abund_df = abund_df.dropna(axis=0, how='all', inplace=False)
abund_df = abund_df.T

metadata = metadata.loc[metadata['Sample_ID'].isin(abund_df.columns),:]
#print(f"Host body site samples: {Counter(metadata['Host body site [UBERON_0000061]'].tolist())}")
#print(f"Host body habitat samples: {Counter(metadata['Host body habitat [UBERON_0000466]'].tolist())}")

## _____________For each body site segregate the abundance data and calculate the basin entropy + diversity metrics_____________
body_sites = set(metadata['Host body site [UBERON_0000061]'])
sitespecific_sampleIDs = {i:metadata.loc[metadata['Host body site [UBERON_0000061]'] == i,'Sample_ID'].tolist() for i in body_sites}
abund_dfs = {k:abund_df[v].dropna(axis=0, how='all', inplace=False).dropna(axis=1, how='all', inplace=False) for k,v in sitespecific_sampleIDs.items()}

# Select datasets with at least 30 samples
abund_dfs = {k:v for k,v in abund_dfs.items() if v.shape[1] >= 60}
print(f"Body site data (taxa X samples):\n {[(k,v.shape) for k,v in abund_dfs.items()]}")


## Downsample and create reps
rand_num = min([v.shape[1] for k,v in abund_dfs.items()]) - 10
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


Body_site_dict = {}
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

        Body_site_dict[f'{name}_Rep{n+1}'] = diversity_dict

main_df = pd.DataFrame(Body_site_dict).T
main_df.to_csv(RESULTS_DIR / f"AllDiversities_data.{Dataset}_entropynormed.{entropy_norm}_taxa.{taxa}_reps.{reps}.csv")



## Plot 1
habitat_groups = dict(metadata.groupby('Host body habitat [UBERON_0000466]')['Host body site [UBERON_0000061]'].apply(set))
habitat_groups = {k:set.intersection(set([i.split("_Rep")[0] for i in Body_site_dict.keys()]), v) for k,v in habitat_groups.items() if len(set.intersection(set([i.split("_Rep")[0] for i in Body_site_dict.keys()]), v)) > 0}
if 'Nasal cavity' in habitat_groups.keys():
    new_order = ['Colon', 'Oral cavity', 'Nasal cavity', 'Vagina']
    habitat_groups = {k: habitat_groups[k] for k in new_order}

sites = [item for sublist in list(habitat_groups.values()) for item in sublist]
'''if 'Nares' in sites:
    sites = [sites[i] for i in [0,2,3,4,1,5]]'''
site_groups = {site:[i for i in main_df.index if site in i] for site in sites}

main_df = main_df.loc[[item for sublist in site_groups.values() for item in sublist],]

# Habitat colors
habitats = list(habitat_groups.keys())
tab = plt.get_cmap("tab10").colors
habitat_colors = dict(zip(habitats, tab[:len(habitats)]))

# Site colors — same color as their habitat
site_to_habitat = {site: habitat 
                   for habitat, sites in habitat_groups.items() 
                   for site in sites}
phase_colors = {site: habitat_colors[site_to_habitat[site]] 
                for site in sites 
                if site in site_to_habitat}

# Min-max normalize each column
df_norm = (main_df - main_df.min()) / (main_df.max() - main_df.min())

# Add phase column
def get_phase(site):
    for phase, sites in site_groups.items():
        if site in sites:
            return phase
    return 'Unknown'

df_norm['Site'] = [get_phase(i) for i in df_norm.index]

# Melt to long format for seaborn
df_long = df_norm.melt(id_vars='Site', var_name='Metric', value_name='Value')

# Plot
fig, ax = plt.subplots(figsize=(16, 5.5))

ax = sns.boxplot(data=df_long, x='Metric', y='Value', hue='Site',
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

# Habitat legend
habitat_elements = [Patch(facecolor=color, label=habitat)
                    for habitat, color in habitat_colors.items()]

# Site legend
site_elements = [Patch(facecolor=phase_colors[site], label=site)
                 for site in sites if site in phase_colors]

# Add both legends
'''leg1 = ax.legend(handles=habitat_elements, title='Habitat',
                 bbox_to_anchor=(1, 1), loc='upper left', fontsize=9)'''
#ax.add_artist(leg1)  # keep first legend when adding second
leg2 = ax.legend(handles=site_elements, title='Body Site',
                 bbox_to_anchor=(1, 1), loc='upper left', fontsize=9)

plt.savefig(RESULTS_DIR / f"AllBox_data.{Dataset}_entropynormed.{entropy_norm}_taxa.{taxa}_rep.{reps}.png", dpi = 300, bbox_inches='tight')
plt.close()



# Plot 2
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
Corr.to_csv(RESULTS_DIR / f"CorrMetrics_data.{Dataset}_entropynormed.{entropy_norm}_taxa.{taxa}-reps.{reps}.csv")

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
plt.savefig(RESULTS_DIR / f"Corr_data.{Dataset}_entropynormed.{entropy_norm}_taxa.{taxa}_rep.{reps}.png"
            , dpi = 300, bbox_inches='tight')
plt.close()