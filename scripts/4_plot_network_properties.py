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

def is_interactive():
    import __main__ as main
    return not hasattr(main, '__file__')

# Parent directory
if is_interactive():
    ROOT = Path(os.getcwd()).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from functions.function_utils import BaseFunctions, ExtraFunctions
from config import NETWORK_DIR, PLOTS_DIR

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR / "network_properties", exist_ok=True)

n_species = 16

bf_ = BaseFunctions(n_species=n_species, tot_edges=None)
ef_ = ExtraFunctions()

network_types = ['ER', 'BA', 'WS', 'SBM']
# Import networks stats
netw_files = natsorted(list(NETWORK_DIR.glob("*Network_stats*.csv")))
netw_stats_dict = {Path(f).name.split('_')[0][3:]:pd.read_csv(f, index_col=0) for f in netw_files}

netw_stats_dfs = []
for k,v in netw_stats_dict.items():
    v1 = [f'{k}-{i}' for i in v.index]
    v.index = v1
    netw_stats_dfs.append(v)
NetwStats_concat = pd.concat(netw_stats_dfs)

col_colors = ['C0', 'C1', 'C2', 'C3']
for col in NetwStats_concat.columns:
    for col_n, net_type in enumerate(network_types):
        df1 = NetwStats_concat.loc[[i for i in NetwStats_concat.index if net_type in i],:]

        plt.hist(df1[col]
                , histtype='step' #filled'
                #, alpha=0.45
                , color=col_colors[col_n]
                , edgecolor=col_colors[col_n]
                , linewidth=1.5
                , label=net_type
                )
            
        plt.title(col)
        plt.legend()
    plt.savefig(PLOTS_DIR / "network_properties" / f"Hist_NetworkProperties_{col}.png", dpi = 300, bbox_inches='tight')
    plt.close()