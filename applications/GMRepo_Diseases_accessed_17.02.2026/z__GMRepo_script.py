import pandas as pd
import numpy as np
import os 
from collections import defaultdict
import sys
from pathlib import Path
from tqdm import tqdm

from glob import glob
from natsort import natsorted

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from scipy.stats import pearsonr, spearmanr

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Parent directory
#ROOT = Path(os.getcwd()).resolve().parent.parent
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from config import GMREPO_DIR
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

taxa_list = ["kingdom","phylum","class","order","family","genus","species"]

valid = {
    'entropy_norm': ['true', 'false']
}

# Should basin entropy measure be normalized or not?
entropy_norm = sys.argv[1] # true, false

for arg, val in zip(['entropy_norm'], [entropy_norm]):
    if val not in valid[arg]:
        raise ValueError(f"Invalid {arg}='{val}'. Choose from: {valid[arg]}")
    
entropy_norm = entropy_norm == 'true'

samp_num = 50

DATA_DIR = GMREPO_DIR / "data" / "abundance" / f"SampleNum.{samp_num}"
DISEASE_DIST_DIR = GMREPO_DIR / "disease_distances"
RESULTS_DIR = GMREPO_DIR / "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# NCBI taxonomy to map taxa names to their lineages
from ete3 import NCBITaxa
ncbi = NCBITaxa()
## First time only — downloads taxonomy (~300MB)
#ncbi.update_taxonomy_database()


# Import the abundance data
all_files = natsorted(list(DATA_DIR.glob("*.csv")))
disease_dict = defaultdict(list)
for f in all_files:
    disease_dict[f.name.split('_')[0]].append(f)
disease_dict = {k: v for k, v in disease_dict.items() if len(v) > 3} # Consider only the disease-conditions with > 3 studies
disease_dict = {k:v[:50] for k,v in disease_dict.items()} # Consider not more than 50 studies


disease_entropy_dict = {}
disease_diversity_dict = {}
for key,value in disease_dict.items():
    disease_diversity_list_list = []
    disease_entropy_list_list = []
    for file1 in tqdm(value):
        rel_df = pd.read_csv(file1, index_col = 0)
        
        # remove unclassified species index
        rel_df = rel_df[rel_df.index != -1]

        lineage_index = []
        for taxid in rel_df.index:
            lineage = ncbi.get_lineage(taxid)[3:6]
            names = ncbi.get_taxid_translator(lineage)
            ranks = ncbi.get_rank(lineage)
            lineage_info = [(names[tid]) for tid in lineage]
            lineage_index.append(lineage_info)

        phylo_df = pd.DataFrame(lineage_index, columns = ['Kingdom', 'Phylum', 'Class'])
        phylo_df.index = rel_df.index

        disease_diversity_list = []
        disease_entropy_list = []
        # Downsampling and bootstrapping
        for run_ in range(50):
            SEED = 50 + run_*107
            rng = np.random.default_rng(SEED)
            rand_k = rng.choice(rel_df.shape[1], size=min(samp_num, rel_df.shape[1]), replace=False)

            rand_df_temp = pd.concat([phylo_df["Phylum"],rel_df[rel_df.columns[rand_k]]], axis = 1)
            rand_df_temp.set_index("Phylum", drop = True, inplace=True)
            rand_df_temp = rand_df_temp.groupby(level = 0).sum()

            abund_df_temp = ef_.binarize_df(rand_df_temp)
            abund_df_temp.loc[abund_df_temp.sum(axis = 1) != 0, abund_df_temp.sum(axis = 0) != 0]
            rand_attr_list = [tuple(abund_df_temp[col]) for col in abund_df_temp.columns]
            if entropy_norm:
                full_basin_entropy = bf_.calculate_basin_entropy_normalized(rand_attr_list)
            else:
                full_basin_entropy = bf_.calculate_basin_entropy(rand_attr_list)

            disease_entropy_list.append(full_basin_entropy)

            # Diversity metrics
            alpha_df = dmc_.alpha_per_sample(rand_df_temp)
            Alpha_q0 = round(alpha_df["q0D_richness"].mean(), 6)
            Alpha_q1 = round(alpha_df["q1D_shannon_eff"].mean(), 6)
            Alpha_q2 = round(alpha_df["q2D_simpson_eff"].mean(), 6)
        
            gamma = dmc_.gamma_diversity(rand_df_temp)
            Gamma_q0 = int(gamma["gamma_q0"])
            Gamma_q1 = round(gamma["gamma_q1"], 6)
            Gamma_q2 = round(gamma["gamma_q2"], 6)
        
            Beta_Jost_q1 = round(dmc_.jost_beta(rand_df_temp, q=1), 6)
            Beta_Whittaker_q0 = round(dmc_.whittaker_beta(rand_df_temp), 6)
        
            baselga  = dmc_.baselga_multisite_fast(rand_df_temp)
            Baselga_bSOR = baselga["bSOR"]
            Baselga_bSIM = baselga["bSIM"]
            Baselga_bNES = baselga["bNES"]

            disease_diversity_list.append([Alpha_q0, Alpha_q1, Alpha_q2
                                            , Gamma_q0, Gamma_q1, Gamma_q2
                                            , Beta_Jost_q1, Beta_Whittaker_q0
                                            , Baselga_bSOR, Baselga_bSIM, Baselga_bNES])

        disease_entropy_list_list.append(np.mean(disease_entropy_list))
        disease_diversity_list_list.append(list(pd.DataFrame(disease_diversity_list).mean(axis=0)))

    disease_diversity_dict[key] = pd.DataFrame([i for i in disease_diversity_list_list], columns=all_metrics[1:])
    disease_entropy_df = pd.DataFrame(disease_entropy_list_list, columns = ['Basin_entropy'])
    disease_entropy_dict[key] = disease_entropy_df



disease_all_diversities_dict = {k:pd.concat([disease_entropy_dict[k],v], axis = 1) for k,v in disease_diversity_dict.items()}
diversity_dict = {}
for k, v in disease_all_diversities_dict.items():
    v.index = [f"{k.split('.')[1]}_{i}" for i in range(len(v))]
    diversity_dict[k.split('.')[1]] = v

## Export results
main_df = pd.concat(diversity_dict.values(), axis = 0)
main_df.to_csv(RESULTS_DIR / f"all_metrics_result_entropynormed.{entropy_norm}_taxa.Phylum.csv")



measure = "Wang"
disease_dist = pd.read_table(DISEASE_DIST_DIR / f'disease_distance_matrix_{measure}.tsv', sep = '\t', index_col=0)
dist_df = disease_dist.loc[diversity_dict.keys(), diversity_dict.keys()]

# Exclude NA rows/cols (e.g. Healthy)
valid_idx = ~dist_df.index.isin(dist_df.index[dist_df.isna().all(axis=1)])
invalid_idx = dist_df.index.isin(dist_df.index[dist_df.isna().all(axis=1)])
invalid_index = dist_df.index[invalid_idx]

dist_df   = dist_df.loc[valid_idx, valid_idx]

# Replace remaining NAs with 1 (maximally dissimilar)
dist_df = dist_df.fillna(1.0)

# Ensure symmetry (floating point safety)
dist_arr = (dist_df.values + dist_df.values.T) / 2
np.fill_diagonal(dist_arr, 0)

# Hierarchical clustering — Ward's
condensed = squareform(dist_arr, checks=False)

for met in ['ward']: #['ward', 'single', 'complete', 'average', 'weighted', 'centroid', 'median']:
    linkage_matrix = linkage(condensed, method=met)

    # Choose number of clusters
    # Plot elbow curve of within-cluster variance

    '''# Elbow plot — last 20 merges
    last      = linkage_matrix[-20:, 2]
    rev_last  = last[::-1]
    idxs      = np.arange(1, len(rev_last) + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(idxs, rev_last, marker="o")
    plt.xlabel("Number of clusters (top merges)")
    plt.ylabel("Merge distance (Ward)")
    plt.title(f"Method -> {met}")
    plt.xticks(idxs)
    plt.show()'''



k = 7  # adjust after inspecting elbow plot
cluster_labels = fcluster(linkage_matrix, k, criterion="maxclust")
cluster_series = pd.Series(cluster_labels,
                            index=dist_df.index, 
                            name="Cluster")

# Print cluster memberships
'''for c in sorted(cluster_series.unique()):
    members = cluster_series[cluster_series == c].index.tolist()
    print(f"\nCluster {c} ({len(members)} diseases):")
    for m in members:
        print(f"  {m}")'''



dark_colors = plt.get_cmap("tab10").colors
# Cluster colour bar
palette = sns.color_palette(palette = dark_colors, n_colors=k)
cluster_colors = cluster_series.map(
    {i+1: palette[i] for i in range(k)}
)
row_colors  = cluster_colors.rename("Cluster")

# Clustermap (heatmap + dendrogram)
# Convert distance → similarity for display
sim_arr = 1 - dist_arr
sim_df  = pd.DataFrame(sim_arr, 
                        index=dist_df.index, 
                        columns=dist_df.columns)

cg = sns.clustermap(
    sim_df,
    row_linkage    = linkage_matrix,
    col_linkage    = linkage_matrix,
    cmap           = "Blues",
    vmin           = 0, vmax = 1,
    row_colors     = row_colors,
    col_colors     = row_colors,
    xticklabels    = True,
    yticklabels    = True,
    figsize        = (8, 8),
    dendrogram_ratio = 0.2,
    colors_ratio   = 0.02,
    linewidths     = 0,
)

# Font size for disease labels
cg.ax_heatmap.set_xticklabels(
    cg.ax_heatmap.get_xticklabels(), fontsize=12, rotation=90)
cg.ax_heatmap.set_yticklabels(
    cg.ax_heatmap.get_yticklabels(), fontsize=12, rotation=0)

cg.figure.suptitle(f"Disease Semantic Similarity ({measure} measure)", 
                 y=1.01, fontsize=14)

plt.savefig(RESULTS_DIR / f"disease_cluster_measure.{measure}.png", dpi = 300, bbox_inches='tight')
plt.close()



'''## Scatter-plots
col_dict = dict(row_colors)
inv_col_dict = dict(zip(invalid_index, len(invalid_index)*['grey']))
disease_color = col_dict | inv_col_dict
count = 0
for metric in all_metrics:
    fig = plt.figure()
    entropy_dict = {}
    for k1, v1 in disease_all_diversities_dict.items():
        m_counts = v1[metric]
        entropy_dict[k1] = (np.nanmean(m_counts), m_counts)
    sorted_diseases = sorted(entropy_dict.items(), key = lambda x:x[1][0], reverse=False)

    for n,a in enumerate(sorted_diseases):
        a1 = a[1][1]
        plt.scatter(x=a1, y=[n]*len(a1), marker='o', color = disease_color[f'{a[0].split(".")[1]}'], s = 80, alpha = 0.7)

    plt.scatter([i[1][0] for i in sorted_diseases], range(len(sorted_diseases))
                , color = 'k'
                , marker='|', s = 100) #, alpha=.7)

    plt.axvline(entropy_dict['1.Healthy'][0], color = 'grey', linestyle = '--')

    plt.yticks(range(len(sorted_diseases)), labels= [i[0].split('.')[1] for i in sorted_diseases], rotation=0, fontsize=10)

    labels = [i[0].split('.')[1] for i in sorted_diseases]
    for tick_label, label in zip(plt.gca().get_yticklabels(), labels):
        tick_label.set_color(disease_color[label])

    plt.xlabel(f'{metric}')
    plt.ylabel("Disease")

    plt.savefig(RESULTS_DIR / f"Scatter_Individualmetric.{count}{metric}_entropynormed.{entropy_norm}_taxa.Phylum.png", dpi = 300, bbox_inches='tight')
    plt.close()

    count += 1

    if entropy_norm:
        break'''



## Boxplots
col_dict = dict(row_colors)
inv_col_dict = dict(zip(invalid_index, len(invalid_index)*['grey']))
disease_color = col_dict | inv_col_dict

count = 0
for metric in all_metrics:
    fig, ax = plt.subplots()
    entropy_dict = {}
    #entropy_dict_med = {}
    for k1, v1 in disease_all_diversities_dict.items():
        m_counts = v1[metric]
        entropy_dict[k1] = (np.nanmedian(m_counts), m_counts)
        #entropy_dict_med[k1] = (np.nanmedian(m_counts), m_counts)
    sorted_diseases = sorted(entropy_dict.items(), key=lambda x: x[1][0], reverse=False)

    for n, a in enumerate(sorted_diseases):
        label = a[0].split(".")[1]
        vals = a[1][1]
        vals = np.array(vals)
        vals = vals[~np.isnan(vals)]  # boxplot chokes on NaNs
        bp = ax.boxplot(vals, positions=[n], vert=False, widths=0.6,
                         patch_artist=False,
                         boxprops=dict(color=disease_color[label], linewidth=1.5),
                         whiskerprops=dict(color=disease_color[label], linewidth=1.5),
                         capprops=dict(color=disease_color[label], linewidth=1.5),
                         medianprops=dict(color=disease_color[label], linewidth=1.5),
                         flierprops=dict(marker='o', markeredgecolor=disease_color[label],
                                          markersize=5, alpha=0.7))

    ax.axvline(entropy_dict['1.Healthy'][0], color='grey', linestyle='--')

    ax.set_yticks(range(len(sorted_diseases)))
    labels = [i[0].split('.')[1] for i in sorted_diseases]
    ax.set_yticklabels(labels, rotation=0, fontsize=10)

    for tick_label, label in zip(ax.get_yticklabels(), labels):
        tick_label.set_color(disease_color[label])

    ax.set_xlabel(f'{metric}')
    ax.set_ylabel("Disease")

    plt.savefig(RESULTS_DIR / f"Box_Individualmetric.{count}{metric}_entropynormed.{entropy_norm}_taxa.Phylum.png", dpi = 300, bbox_inches='tight')
    plt.close()

    count += 1
    if entropy_norm:
        break



## Correlation among metrics
cols = main_df.columns
corr = pd.DataFrame(np.nan, index=cols, columns=cols)
pval = pd.DataFrame(np.nan, index=cols, columns=cols)

for i, col1 in enumerate(cols):
    for j, col2 in enumerate(cols):
        if i > j:
            x = main_df[col1]
            y = main_df[col2]
            valid = x.notna() & y.notna()
            r, p = spearmanr(x[valid], y[valid])

            corr.loc[col1, col2] = r
            pval.loc[col1, col2] = p

# Keep only significant correlations
Corr = corr.where(pval < 0.05)
Corr.to_csv(RESULTS_DIR / f"CorrMetrics_entropynormed.{entropy_norm}_taxa.Phylum.csv")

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
plt.savefig(RESULTS_DIR / f"Corr_entropynormed.{entropy_norm}_taxa.Phylum.png", dpi = 300, bbox_inches='tight')
plt.close()