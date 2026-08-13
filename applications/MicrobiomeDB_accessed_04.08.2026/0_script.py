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

# Parent directory
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from config import MICROBIOMEDB_DIR
from functions.function_utils import BaseFunctions, ExtraFunctions
from functions.diversity_metrics import DiversityMetricsCalculator

# Import functions
bf_ = BaseFunctions(n_species=None, tot_edges=None)
ef_ = ExtraFunctions()
dmc_ = DiversityMetricsCalculator()


all_metrics = ["Basin_entropy", "Alpha_q0", "Alpha_q1", "Alpha_q2", "Gamma_q0", "Gamma_q1", "Gamma_q2", "Beta_Jost_q1", "Beta_Whittaker_q0", "Baselga_bSOR", "Baselga_bSIM", "Baselga_bNES"]

taxa_dict = {"kingdom": "EUPATH_0009251",
             "phylum": "EUPATH_0009252", 
             "class": "EUPATH_0009253", 
             "order": "EUPATH_0009254", 
             "family": "EUPATH_0009255", 
             "genus": "EUPATH_0009256", 
             "species": "EUPATH_0009257"}

# Specify dataset
Dataset = sys.argv[1] #'HMP_WGS', 'HMP_V13', 'HMP_V35'
DATA_DIR = MICROBIOMEDB_DIR / "data" / Dataset
RESULTS_DIR = MICROBIOMEDB_DIR / "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Import data
abund_import = pd.read_table(glob(f"{DATA_DIR}/*_assay.txt")[0], sep = '\t', low_memory=False)
metadata = pd.read_table(glob(f"{DATA_DIR}/*_Sample_subsettedData.txt")[0], sep = '\t')

# Specify taxa
taxa = sys.argv[2]
abund_df = abund_import.copy(deep=True)
taxa_cols = [i for i in abund_df.columns if '_'.join(i.split('[')[-1].split('_')[:2]) == taxa_dict[taxa]]
abund_df = abund_df[['Sample_Id'] + taxa_cols]
abund_df.set_index('Sample_Id', inplace=True, drop=True)
abund_df.index.name = "Sample_ID"
abund_df = abund_df.dropna(axis=1, how='all', inplace=False)
abund_df = abund_df.dropna(axis=0, how='all', inplace=False)
abund_df = abund_df.T

metadata = metadata.loc[metadata['Sample_ID'].isin(abund_df.columns),:]
print(f"Host body site samples: {Counter(metadata['Host body site [UBERON_0000061]'].tolist())}")
print(f"Host body habitat samples: {Counter(metadata['Host body habitat [UBERON_0000466]'].tolist())}")

## _____________For each body site segregate the abundance data and calculate the basin entropy + diversity metrics_____________
body_sites = set(metadata['Host body site [UBERON_0000061]'])
sitespecific_sampleIDs = {i:metadata.loc[metadata['Host body site [UBERON_0000061]'] == i,'Sample_ID'].tolist() for i in body_sites}
abund_dfs = {k:abund_df[v].dropna(axis=0, how='all', inplace=False).dropna(axis=1, how='all', inplace=False) for k,v in sitespecific_sampleIDs.items()}

# Select datasets with at least 30 samples
abund_dfs = {k:v for k,v in abund_dfs.items() if v.shape[1] >= 30}

# Downsample to the lowest number of samples from all the datasets so the metrics are unbiased
rand_num = min([v.shape[1] for k,v in abund_dfs.items()])
rand_abund_dfs = {}
for name,df_temp in abund_dfs.items():
    rng = np.random.default_rng(42)
    rand_k = rng.choice(df_temp.shape[1], size=rand_num, replace=False)    
    df_temp = df_temp[df_temp.columns[rand_k]].dropna(axis = 0, how='all')
    
    rand_abund_dfs[name] = df_temp

Body_site_dict = {}
for name,rand_df_temp in tqdm(rand_abund_dfs.items()):
    diversity_dict = {}

    # Basin entropy
    abund_df_temp = ef_.binarize_df(rand_df_temp)
    rand_attr_list = [tuple(abund_df_temp[col]) for col in abund_df_temp.columns]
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

    Body_site_dict[name] = diversity_dict

# Output resulting dataframe
main_df = pd.DataFrame(Body_site_dict).T
main_df.to_csv(RESULTS_DIR / f"AllDiversities_data.{Dataset}_taxa.{taxa}.csv")


# Plot the correlation among metrics
Corr = main_df.corr().mask(
    np.triu(np.ones(main_df.corr().shape, dtype=bool), k=0)
)
Corr.to_csv(RESULTS_DIR / f"CorrMetrics_data.{Dataset}_taxa.{taxa}.csv")

plt.figure(figsize=(8,7))
sns.heatmap(Corr, cmap='coolwarm_r', center=0, vmin=-1, vmax=1, annot=True, fmt='.2')
plt.savefig(RESULTS_DIR / f"CorrMetrics_data.{Dataset}_taxa.{taxa}.png", dpi = 300, bbox_inches='tight')
plt.close()


# Plot the diversity metrics grouped by host habitat
habitat_groups = dict(metadata.groupby('Host body habitat [UBERON_0000466]')['Host body site [UBERON_0000061]'].apply(set))
habitat_groups = {k:set.intersection(set(Body_site_dict.keys()), v) for k,v in habitat_groups.items() if len(set.intersection(set(Body_site_dict.keys()), v)) > 0}

paired = plt.get_cmap("Paired").colors
light_colors = paired[0::2]
dark_colors = paired[1::2]

habitats = list(habitat_groups.keys())
if Dataset=='HMP_WGS':
    habitats = [habitats[i] for i in [0,2,1,3]]

habitat_colors = dict(
    zip(habitats, dark_colors[:len(habitat_groups)])
)

n_habitats = len(habitats)

# Min-max normalize each column
df_norm = (main_df - main_df.min()) / (main_df.max() - main_df.min())

# Add habitat column
def get_habitat(site):
    for habitat, sites in habitat_groups.items():
        if site in sites:
            return habitat
    return 'Unknown'

df_norm['Habitat'] = [get_habitat(i) for i in df_norm.index]

# Melt to long format for seaborn
df_long = df_norm.melt(id_vars='Habitat', var_name='Metric', value_name='Value')

# Plot
fig, ax = plt.subplots(figsize=(16, 5.5))

ax = sns.boxplot(data=df_long, x='Metric', y='Value', hue='Habitat',
                palette=habitat_colors, linewidth=1.5, fill=False, gap=.22,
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
ax.legend(title='Habitat', bbox_to_anchor=(1, 1), loc='upper left', fontsize=10)

plt.savefig(RESULTS_DIR / f"Box_data.{Dataset}_taxa.{taxa}.png", dpi = 300, bbox_inches='tight')
plt.close()