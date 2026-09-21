import pandas as pd
import numpy as np
from collections import Counter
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
## This can be either converted to a loop from 0 to 3,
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

os.makedirs(ENTROPY_RESULTS_DIR / 'plots', exist_ok=True)
RESULT_DIR = ENTROPY_RESULTS_DIR / 'plots'

n_species = 16

bf_ = BaseFunctions(n_species=n_species, tot_edges=None)
ef_ = ExtraFunctions()

network_types = ['ER', 'BA', 'WS', 'SBM']

network_type = network_types[network_num]
files = natsorted(list(ATTRACTOR_DIR.glob(f'*_Attractors_N.{network_type}*.csv')))
name_dfs = {Path(f).name.split('_')[0]:pd.read_csv(f, index_col=0) for f in files}


entropies = []
eff_attractors = []
lengths = []
max_basin_weight = []
sum_sq_basin_weight = []
for name, df in name_dfs.items():
    final_attractors = df.T.to_numpy().tolist()

    entropy = bf_.calculate_basin_entropy(final_attractors)
    eff_attractor = np.exp(entropy)
    
    unique_attractors = Counter([tuple(i) for i in final_attractors])
    basin_sorted_unique_attractors = {k:v for k,v in sorted(unique_attractors.items(), key=lambda x:x[1], reverse=True)}
    Attractor_info = pd.DataFrame(basin_sorted_unique_attractors.items(), columns = ['Attractor', 'Basin Size'])
    Attractor_info['Basin Weight'] = Attractor_info['Basin Size'] / len(final_attractors)

    entropies.append(entropy)
    eff_attractors.append(eff_attractor)
    lengths.append(Attractor_info.shape[0])
    max_basin_weight.append(np.max(Attractor_info['Basin Weight']))
    sum_sq_basin_weight.append(np.sum(Attractor_info['Basin Weight']**2))

# _________________________________
# Plot 1, 2 (Basin entropy)
fig, axes = plt.subplots(1,1, figsize = (8,6))
sc = axes.scatter(entropies, max_basin_weight, c=lengths, cmap='rainbow', s = 90, alpha=.7)
corr = ef_.sig_correlation(entropies, max_basin_weight)
fig.colorbar(sc, ax=axes, label='Number of attractors')
axes.set_xlabel('Basin entropy ('+r'$-\sum_i{p_{i} * \ln{p_{i}}}$'+')')
axes.set_ylabel('Weight of dominant attractor ('+r'$\max(p_{i})$'+')')
plt.savefig(RESULT_DIR / f'scatter_dominantbasin_entropy_{network_type}_{corr}.png', dpi=300, bbox_inches='tight')

fig, axes = plt.subplots(1,1, figsize = (8,6))
sc = axes.scatter(entropies, sum_sq_basin_weight, c=lengths, s=90,cmap='rainbow', alpha=.7)
corr = ef_.sig_correlation(entropies, sum_sq_basin_weight)
fig.colorbar(sc, ax=axes, label='Number of attractors')
axes.set_xlabel('Basin entropy ('+r'$-\sum_i{p_{i} * \ln{p_{i}}}$'+')')
axes.set_ylabel('Predictability ('+r'$\sum_i{p_{i}^2}$'+')')
plt.savefig(RESULT_DIR / f'scatter_predictability_entropy_{network_type}_{corr}.png', dpi=300, bbox_inches='tight')