import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from natsort import natsorted
from glob import glob
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
import seaborn as sns
import os
import sys

# Parent directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from functions.function_utils import BaseFunctions, ExtraFunctions
from config import NETWORK_DIR, DIVERSITY_RESULTS_DIR

os.makedirs(DIVERSITY_RESULTS_DIR / "plots", exist_ok=True)

n_species = 16

bf_ = BaseFunctions(n_species=n_species, tot_edges=None)
ef_ = ExtraFunctions()

network_types = ['ER', 'BA', 'WS', 'Regular', 'SBM', 'Spatial_RGG', 'Core_Periphery']
metrics = ["Alpha_q0", "Alpha_q1", "Alpha_q2", "Gamma_q0", "Gamma_q1", "Gamma_q2", "Beta_Jost_q1", "Beta_Whittaker_q0", "Baselga_bSOR"]

for metric in metrics:
    # Import diversity metrics' results
    files = natsorted(list(DIVERSITY_RESULTS_DIR.glob(f"*{metric}.csv")))
    name_dict = {Path(f).name.split('_div')[0]:pd.read_csv(f, index_col=0) for f in files}
    name_dict = dict(sorted(name_dict.items(), key=lambda x: network_types.index(x[0])))

    metric_dfs = []
    for k_,v_ in name_dict.items():
        v1_ = [f'{i}-{k_}' for i in v_.index]
        v_.index = v1_
        metric_dfs.append(v_)
    Metric_concat = pd.concat(metric_dfs)


    # Import networks stats
    netw_files = natsorted(list(NETWORK_DIR.glob("*Network_stats*.csv")))
    netw_stats_dict = {Path(f).name.split('_')[0][3:]:pd.read_csv(f, index_col=0) for f in netw_files}

    netw_stats_dfs = []
    for k,v in netw_stats_dict.items():
        v1 = [f'{k}-{i}' for i in v.index]
        v.index = v1
        netw_stats_dfs.append(v)

    NetwStats_concat = pd.concat(netw_stats_dfs)
    NetwStats_concat = NetwStats_concat.loc[Metric_concat.index]

    # Plot 1
    '''for num in range(len(Metric_concat.columns)):
        rand_state_num = Metric_concat.columns[num]
        
        for net_type in network_types:
            df1 = Metric_concat.loc[[i for i in Metric_concat.index if net_type in i],:]
            df2 = NetwStats_concat.loc[[i for i in NetwStats_concat.index if net_type in i],:]

            fig, axes = plt.subplots(2, 4, figsize=(4*5, 2*5))

            for ax, col in zip(axes.flat, df2.columns):
                corr = spearmanr(df1[rand_state_num], df2[col])
                if corr[1] < 0.05:
                    ax.scatter(df1[rand_state_num], df2[col], label=f'r: {corr[0]:.3f}', alpha=0.4)
                else:
                    ax.scatter(df1[rand_state_num], df2[col], label=f'r: ns', alpha=0.05, color='grey')
                ax.set_xlabel(f'{metric}')
                ax.set_ylabel(col)
                ax.set_title(col)
                ax.legend(loc='best')

            plt.suptitle(f'Correlation between {metric} and network properties: Network type: {net_type}, N(Input final states): {rand_state_num}', y=.95, fontsize=14)
            axes.flat[-1].set_visible(False)
            plt.savefig(DIVERSITY_RESULTS_DIR / "plots" / f"spearman_{metric}_{net_type}_{rand_state_num}_corr.png", dpi = 300, bbox_inches='tight')
            plt.close()'''

    for net_type in network_types:
        df1 = Metric_concat.loc[[i for i in Metric_concat.index if net_type in i],:]
        df2 = NetwStats_concat.loc[df1.index,:]

        corr_df = ef_.cross_corr(df1, df2).T

        ax = sns.heatmap(corr_df, cmap='RdBu', annot=True, fmt='.4f', center=0, cbar=True)
        ax.collections[0].colorbar.set_label("Correlation")

        plt.title(f"{metric} v/s network properties, Network type: {net_type}", y=1.02)
        plt.xlabel("N(Input final states)")

        plt.savefig(DIVERSITY_RESULTS_DIR / "plots" / f"Correlation_{net_type}_{metric}.png", dpi = 300, bbox_inches='tight')
        plt.close()

    # Plot 2
    colors = ['steelblue', 'tomato', 'mediumseagreen', 'mediumpurple', 'sandybrown', 'hotpink', '#90e4c1']
    for num in range(len(Metric_concat.columns)):
        rand_state_num = Metric_concat.columns[num]

        fig, ax = plt.subplots(1, 1, figsize=(6, 5.5))
        for n,net_type in enumerate(network_types):
            df1 = Metric_concat.loc[[i for i in Metric_concat.index if net_type in i],:]
            sns.kdeplot(df1[rand_state_num], color=colors[n], label=net_type, alpha=0.2, fill=True, linewidth=2, ax=ax)

            ax.set_title(f'N(Input final states) = {rand_state_num}')
            ax.set_xlabel(f'{metric}')
            ax.legend(title='Network Type', loc='best')

        plt.savefig(DIVERSITY_RESULTS_DIR / "plots" / f"Histogram_{metric}_{rand_state_num}.png", dpi = 300, bbox_inches='tight')
        plt.close()


    # Plot 3
    heat_df = pd.DataFrame(np.nan, columns=[f'65536\nvs\n16384', f'65536\nvs\n1024', f'65536\nvs\n64', f'65536\nvs\n16'], index = network_types)
    for n, net_type in enumerate(network_types):
        df_sub = Metric_concat.loc[[i for i in Metric_concat.index if net_type in i],:]

        for col in df_sub.columns[1:]:
            heat_df.loc[net_type,f'65536\nvs\n{col}'] = ef_.sig_correlation_of_dfs(df_sub['65536'], df_sub[col])

    ax = sns.heatmap(heat_df, cmap='RdBu', annot=True, fmt='.4f', center=0, cbar=True)
    ax.collections[0].colorbar.set_label("Correlation")
    plt.ylabel("Network types")
    plt.savefig(DIVERSITY_RESULTS_DIR / "plots" / f"Correlations_{metric}.png", dpi = 300, bbox_inches='tight')
    plt.close()