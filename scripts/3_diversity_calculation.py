import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from natsort import natsorted
import sys
import os
from glob import glob
from pathlib import Path
import random
import seaborn as sns
from tqdm import tqdm

def is_interactive():
    import __main__ as main
    return not hasattr(main, '__file__')

## Parent directory
## &
## The script runs only for one instance -> network_num=0 => network_type=ER
## This can be either converted to a loop from 0 to 3,
## or the script can be run parallely with <network_num> as an input argument with sys.argv[1].
if is_interactive():
    ROOT = Path(os.getcwd()).resolve().parent
    network_num = 0
else:
    ROOT = Path(__file__).resolve().parent.parent
    network_num = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sys.path.insert(0, str(ROOT))

from functions.diversity_metrics import DiversityMetricsCalculator
from config import ATTRACTOR_DIR, DIVERSITY_RESULTS_DIR

os.makedirs(DIVERSITY_RESULTS_DIR, exist_ok=True)

n_species = 16

dmc_ = DiversityMetricsCalculator()

metrics = ["Alpha_q0", "Alpha_q1", "Alpha_q2"
          ,"Gamma_q0", "Gamma_q1", "Gamma_q2"
          ,"Beta_Whittaker_q0", "Beta_Jost_q1"
          #,"Beta_Sorensen"
          , "Baselga_bSOR"
          ]

rand_states = [2**16, 2**14, 2**10, 2**6, 2**4]

network_types = ['ER', 'BA', 'WS', 'SBM']
network_type = network_types[network_num]

files = natsorted(list(ATTRACTOR_DIR.glob(f"*_Attractors_N.{network_type}*.csv")))
name_dfs = {Path(f).name.split('_')[0]:pd.read_csv(f, index_col=0) for f in files}

states_dict = {}
for k_ in rand_states:
    diversitymetric_df = pd.DataFrame(columns = metrics, index= [f'{i}' for i in range(500)])

    for name, df in tqdm(name_dfs.items(), desc='loading...'):
        diversity_dict = {}

        if k_ == 2**16:
            abund_df = df
        else:
            random_indices = random.sample(population=range(df.shape[1]), k = k_)
            abund_df = df.iloc[:,random_indices]

        alpha_df = dmc_.alpha_per_sample(abund_df)
        diversity_dict["Alpha_q0"] = round(alpha_df["q0D_richness"].mean(), 6)
        diversity_dict["Alpha_q1"] = round(alpha_df["q1D_shannon_eff"].mean(), 6)
        diversity_dict["Alpha_q2"] = round(alpha_df["q2D_simpson_eff"].mean(), 6)

        gamma = dmc_.gamma_diversity(abund_df)
        diversity_dict["Gamma_q0"] = int(gamma["gamma_q0"])
        diversity_dict["Gamma_q1"] = round(gamma["gamma_q1"], 6)
        diversity_dict["Gamma_q2"] = round(gamma["gamma_q2"], 6)

        diversity_dict["Beta_Whittaker_q0"] = round(dmc_.whittaker_beta(abund_df), 6)
        diversity_dict["Beta_Jost_q1"] = round(dmc_.jost_beta(abund_df, q=1), 6)
        #diversity_dict["Beta_Sorensen"] = round(dmc_.mean_pairwise_bsor(abund_df), 6)
        diversity_dict["Baselga_bSOR"]  = round(dmc_.baselga_multisite_bSOR(abund_df), 6)

        diversitymetric_df.loc[name,:] = list(diversity_dict.values())

    states_dict[k_] = diversitymetric_df


df_temp = pd.DataFrame(columns=rand_states, index= [f'{i}' for i in range(500)])
for metric in metrics:
    for state in rand_states:
        df_temp[state] = states_dict[state][metric]

    df_temp.to_csv(DIVERSITY_RESULTS_DIR / f'{network_type}_diversity_df_{metric}.csv')
    ax = sns.heatmap(df_temp.apply(pd.to_numeric), cbar=True)
    plt.title(f'{network_type}')
    ax.collections[0].colorbar.set_label(f"{metric}")
    plt.ylabel("Experiment number")
    plt.xlabel("Number of input final states")
    plt.savefig(DIVERSITY_RESULTS_DIR / f'{network_type}_diversity_df_{metric}.png', dpi = 300, bbox_inches='tight')
    plt.close()
