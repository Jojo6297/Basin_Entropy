import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from natsort import natsorted
from glob import glob
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from matplotlib.patches import Patch
import seaborn as sns
import os
import sys
from collections import Counter

def is_interactive():
    import __main__ as main
    return not hasattr(main, '__file__')

# Parent directory
if is_interactive():
    ROOT = Path(os.getcwd()).resolve().parent
    attr_num = 0
else:
    ROOT = Path(__file__).resolve().parent.parent
    attr_num = int(sys.argv[1])

sys.path.insert(0, str(ROOT))

from functions.function_utils import BaseFunctions, ExtraFunctions
from config import NETWORK_DIR, ENTROPY_RESULTS_DIR, DIVERSITY_RESULTS_DIR, PLOTS_DIR

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR / 'separate_network_results', exist_ok=True)

n_species = 16

bf_ = BaseFunctions(n_species=n_species, tot_edges=None)
ef_ = ExtraFunctions()

network_types = ['ER', 'BA', 'WS', 'SBM']
final_states = [2**16, 2**14, 2**10, 2**6, 2**4]
metrics = ["Alpha_q1", "Gamma_q0", "Gamma_q1", "Gamma_q2", "Beta_Jost_q1", "Beta_Whittaker_q0", "Baselga_bSOR"]

## ______________________________________
# Import entropy results
if attr_num == 0:
    entropy_files = natsorted(list(ENTROPY_RESULTS_DIR.glob("*.csv")))
    name_dict = {Path(f).name.split('_en')[0]:pd.read_csv(f, index_col=0) for f in entropy_files}
    name_dict = dict(sorted(name_dict.items(), key=lambda x: network_types.index(x[0])))
    entropy_dfs = []
    for k_,v_ in name_dict.items():
        v1_ = [f'{i}-{k_}' for i in v_.index]
        v_.index = v1_
        entropy_dfs.append(v_)
    Entropy_concat = pd.concat(entropy_dfs)

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    plt.subplots_adjust(hspace=.3)
    axs = axes.flatten()
    heat_df = pd.DataFrame(np.nan, columns=[f'65536\nvs\n16384', f'65536\nvs\n1024', f'65536\nvs\n64', f'65536\nvs\n16'], index = network_types)
    for n, net_type in enumerate(network_types):
        df_sub = Entropy_concat.loc[[i for i in Entropy_concat.index if net_type in i],:]
        for col in df_sub.columns[1:]:
            heat_df.loc[net_type,f'65536\nvs\n{col}'] = ef_.sig_correlation_of_dfs(df_sub['65536'], df_sub[col])
    sns.heatmap(heat_df, cmap='RdBu', annot=True, fmt='.4f', center=0, cbar=True, ax=axs[0])
    axs[0].collections[0].colorbar.set_label("Correlation")
    axs[0].set_title(f"Basin entropy")
    axs[0].set_yticklabels(network_types, rotation=90)

    # Import diversity metrics' results
    for n__, metric in enumerate(metrics):
        diversity_files = natsorted(list(DIVERSITY_RESULTS_DIR.glob(f"*{metric}.csv")))
        name_dict = {Path(f).name.split('_div')[0]:pd.read_csv(f, index_col=0) for f in diversity_files}
        name_dict = dict(sorted(name_dict.items(), key=lambda x: network_types.index(x[0])))

        metric_dfs = []
        for k_,v_ in name_dict.items():
            v1_ = [f'{i}-{k_}' for i in v_.index]
            v_.index = v1_
            metric_dfs.append(v_)
        Metric_concat = pd.concat(metric_dfs)

        heat_df = pd.DataFrame(np.nan, columns=[f'65536\nvs\n16384', f'65536\nvs\n1024', f'65536\nvs\n64', f'65536\nvs\n16'], index = network_types)
        for n, net_type in enumerate(network_types):
            df_sub = Metric_concat.loc[[i for i in Metric_concat.index if net_type in i],:]
            for col in df_sub.columns[1:]:
                heat_df.loc[net_type,f'65536\nvs\n{col}'] = ef_.sig_correlation_of_dfs(df_sub['65536'], df_sub[col])  
        sns.heatmap(heat_df, cmap='RdBu', annot=True, fmt='.4f', center=0, cbar=True, ax=axs[n__+1])
        axs[n__+1].collections[0].colorbar.set_label("Correlation")
        axs[n__+1].set_title(f"{metric}")
        axs[n__+1].set_yticklabels(network_types, rotation=90)
    plt.savefig(PLOTS_DIR / f"Robustness_allmetrics.png", dpi = 300, bbox_inches='tight')
    plt.close()

## ______________________________________
# Import entropy results
entropy_files = natsorted(list(ENTROPY_RESULTS_DIR.glob("*.csv")))
name_dict = {Path(f).name.split('_en')[0]:pd.read_csv(f, index_col=0)[f'{final_states[attr_num]}'] for f in entropy_files}
name_dict = dict(sorted(name_dict.items(), key=lambda x: network_types.index(x[0])))
entropy_dfs = []
for k_,v_ in name_dict.items():
    v1_ = [f'{i}-{k_}' for i in v_.index]
    v_.index = v1_
    entropy_dfs.append(v_)
Entropy_concat = pd.concat(entropy_dfs).to_frame(name='Basin_entropy')

all_metric_df = pd.DataFrame()
for metric in metrics:
    # Import diversity metrics' results
    diversity_files = natsorted(list(DIVERSITY_RESULTS_DIR.glob(f"*{metric}.csv")))
    name_dict = {Path(f).name.split('_div')[0]:pd.read_csv(f, index_col=0)[f'{final_states[attr_num]}'] for f in diversity_files}
    name_dict = dict(sorted(name_dict.items(), key=lambda x: network_types.index(x[0])))

    metric_dfs = []
    for k_,v_ in name_dict.items():
        v1_ = [f'{i}-{k_}' for i in v_.index]
        v_.index = v1_
        metric_dfs.append(v_)
    Metric_concat = pd.concat(metric_dfs).to_frame(name=f'{metric}')
    all_metric_df = pd.concat([all_metric_df, Metric_concat], axis=1)
All_metric_concat = pd.concat([Entropy_concat, all_metric_df], axis = 1)

## ______________________________________
## Plot 0 (correlation between all the metrics)
cols = All_metric_concat.columns
corr = pd.DataFrame(np.nan, index=cols, columns=cols)
pval = pd.DataFrame(np.nan, index=cols, columns=cols)
for i, col1 in enumerate(cols):
    for j, col2 in enumerate(cols):
        if i > j:
            x = All_metric_concat[col1]
            y = All_metric_concat[col2]
            valid = x.notna() & y.notna()
            r, p = pearsonr(x[valid], y[valid])

            corr.loc[col1, col2] = r
            pval.loc[col1, col2] = p

# Keep only significant correlations
Corr = corr.where(pval < 0.05)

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
plt.savefig(PLOTS_DIR / f"Corr_MetricsAll_{final_states[attr_num]}.png", dpi = 300, bbox_inches='tight')
plt.close()


## ______________________________________
# Import networks stats
netw_files = natsorted(list(NETWORK_DIR.glob("*Network_stats*.csv")))
netw_stats_dict = {Path(f).name.split('_')[0][3:]:pd.read_csv(f, index_col=0) for f in netw_files}
netw_stats_dfs = []
for k,v in netw_stats_dict.items():
    v1 = [f'{k}-{i}' for i in v.index]
    v.index = v1
    netw_stats_dfs.append(v)
NetwStats_concat = pd.concat(netw_stats_dfs)
NetwStats_concat = NetwStats_concat.loc[All_metric_concat.index]

## ______________________________________
# Plot 2 (Corr netw properties and metrics - per network type)
for net_type in network_types:
    df1 = All_metric_concat.loc[[i for i in All_metric_concat.index if net_type in i],:]
    df2 = NetwStats_concat.loc[df1.index,:]

    corr_df = ef_.cross_corr(df1, df2).T

    ax = sns.heatmap(corr_df, cmap='RdBu', annot=True, fmt='.2f', center=0, cbar=True)
    ax.collections[0].colorbar.set_label("Correlation")

    plt.title(f"Network type: {net_type}, N(Input final states): {final_states[attr_num]}", y=1.02)
    plt.ylabel("Network properties")
    plt.xlabel("Diversity metrics")
    plt.savefig(PLOTS_DIR / 'separate_network_results' / f"Correlation_net.{net_type}_attr.{final_states[attr_num]}.png", dpi = 300, bbox_inches='tight')
    plt.close()


## ______________________________________
# Plot 3 (Corr netw properties and metrics - all networks combined)
df1 = All_metric_concat
df2 = NetwStats_concat.loc[df1.index,:]
corr_df = ef_.cross_corr(df1, df2).T

ax = sns.heatmap(corr_df, cmap='RdBu', annot=True, fmt='.2f', center=0, cbar=True)
ax.collections[0].colorbar.set_label("Correlation")
plt.title(f"N(Input final states): {final_states[attr_num]}", y=1.02)
plt.ylabel("Network properties")
plt.xlabel("Diversity metrics")
plt.savefig(PLOTS_DIR / f"Correlation_net.all_attr.{final_states[attr_num]}.png", dpi = 300, bbox_inches='tight')
plt.close()

## ______________________________________
# Plot 4 (Histogram distribution of metrics per network)
colors = ['steelblue', 'tomato', 'mediumseagreen', 'hotpink']
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
plt.subplots_adjust(hspace=.3)
for num, ax in zip(range(len(All_metric_concat.columns)), axes.flatten()):
    metric = All_metric_concat.columns[num]

    for n,net_type in enumerate(network_types):
        df1 = All_metric_concat.loc[[i for i in All_metric_concat.index if net_type in i],:]
        ax.hist(df1[metric], color=colors[n], label=net_type, histtype='step', alpha=1)

        ax.set_title(f'{metric}')
        ax.legend(title='Network Type', loc='best')

plt.suptitle(f'N(final input states): {final_states[attr_num]}', y=.93)
plt.savefig(PLOTS_DIR / f"Histogram_{final_states[attr_num]}.png", dpi = 300, bbox_inches='tight')
plt.close()