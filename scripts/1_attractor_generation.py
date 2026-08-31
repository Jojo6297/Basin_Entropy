import pandas as pd
import sys
import os
from glob import glob
from natsort import natsorted

from pathlib import Path

# Parent directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from functions.function_utils import BaseFunctions, ExtraFunctions
from config import NETWORK_DIR, ATTRACTOR_DIR

os.makedirs(ATTRACTOR_DIR, exist_ok=True)

## The script runs only for one instance -> Exp_num=0.
## This can be either converted to a loop from 0 to however many network repititions one has,
## or the script can be run parallely with <Exp_num> as an input argument for all the network repititions.
Exp_num = int(sys.argv[1])
n_species = 16

bf_ = BaseFunctions(n_species=n_species, tot_edges=None)
ef_ = ExtraFunctions()

network_type = ['ER', 'BA', 'WS', 'Regular', 'SBM', 'Spatial_RGG', 'Core_Periphery']

files = natsorted(list(NETWORK_DIR.glob(f"{Exp_num}_Adjacency*.csv")))
print(files)
name_dfs = {Path(f).name:pd.read_csv(f, index_col=0) for f in files}

init_conditions = bf_.generate_initial_conditions()
if Exp_num == 0:
    init_conditions.to_csv(ATTRACTOR_DIR / f"Initial_conditions_Init.{init_conditions.shape[1]}.csv")

for name, int_df in name_dfs.items():
    att_name = name.split('_E.')[0].replace("Adjacency", "Attractors")
    attractors = pd.DataFrame(bf_.generate_attractors(init_conditions, int_df)).T
    attractors.to_csv(ATTRACTOR_DIR / f"{att_name}_Init.{attractors.shape[1]}.csv")
