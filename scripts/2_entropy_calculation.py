import pandas as pd
import matplotlib.pyplot as plt
from natsort import natsorted
import sys
import os
from glob import glob
from pathlib import Path
import random
import seaborn as sns

def is_interactive():
    import __main__ as main
    return not hasattr(main, '__file__')

## Parent directory
## &
## The script runs only for one instance -> network_num=0 => network_type=ER
## This can be either converted to a loop from 0 to 6,
## or the script can be run parallely with <network_num> as an input argument with sys.argv[1].
if is_interactive():
    ROOT = Path(os.getcwd()).resolve().parent
    network_num = 0
else:
    ROOT = Path(__file__).resolve().parent.parent
    network_num = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sys.path.insert(0, str(ROOT))

from functions.function_utils import BaseFunctions, ExtraFunctions
from config import ATTRACTOR_DIR, ENTROPY_RESULTS_DIR

os.makedirs(ENTROPY_RESULTS_DIR, exist_ok=True)

n_species = 16

bf_ = BaseFunctions(n_species=n_species, tot_edges=None)
ef_ = ExtraFunctions()

network_types = ['ER', 'BA', 'WS', 'SBM']

network_type = network_types[network_num]

files = natsorted(list(ATTRACTOR_DIR.glob(f'*_Attractors_N.{network_type}*.csv')))

name_dfs = {Path(f).name.split('_')[0]:pd.read_csv(f, index_col=0) for f in files}

entropy_df = pd.DataFrame(columns = [2**16, 2**14, 2**10, 2**6, 2**4], index= [f'{i}' for i in range(500)])

for name, df in name_dfs.items():
    entropy_dict = {}
    final_attractors = df.T.to_numpy().tolist()
    entropy_dict[2**16] = bf_.calculate_basin_entropy(final_attractors)

    for k_ in (2**14, 2**10, 2**6, 2**4):
        random_indices = random.sample(population=range(len(final_attractors)), k = k_)
        random_attractors = [final_attractors[i] for i in random_indices]
        entropy_dict[k_] = bf_.calculate_basin_entropy(random_attractors)

    entropy_df.loc[name,:] = list(entropy_dict.values())

entropy_df.to_csv(ENTROPY_RESULTS_DIR / f"{network_type}_entropy_df.csv")

ax = sns.heatmap(entropy_df.apply(pd.to_numeric), cbar=True)
ax.collections[0].colorbar.set_label("Basin entropy")
plt.title(f'{network_type}')
plt.ylabel("Experiment number")
plt.xlabel("Number of input final states")
plt.savefig(ENTROPY_RESULTS_DIR / f"{network_type}_entropy_df.png", dpi=300, bbox_inches='tight')
plt.close()
