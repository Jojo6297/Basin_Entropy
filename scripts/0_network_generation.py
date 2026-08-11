import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os
from pathlib import Path

# Parent directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from functions.network_generator_functions import SignedNetworkGenerator, NetworkAnalyzer
from config import NETWORK_DIR

os.makedirs(NETWORK_DIR, exist_ok=True)

## The script runs only for one instance -> Exp_num=0. 
## This can be either converted to a loop from 0 to however many network repititions one wants to create,
## or the script can be run parallely with <Exp_num> and varying <SEED> as input arguments to create multiple networks.
Exp_num = 0 #int(sys.argv[1])
SEED = 42 #int(sys.argv[2])

N_NODES = 16
TARGET_DENSITY = 0.35

SEED_STEP = 997
MAX_TRIES = 50


gen = SignedNetworkGenerator(n_nodes=N_NODES, target_density=TARGET_DENSITY, seed=SEED)
networks, adjacency = gen.build_all_networks()

# Save networks
for (name, A), G in zip(adjacency.items(), networks.values()):
    A.to_csv(NETWORK_DIR / f"{Exp_num}_Adjacency_N.{name}_E.{G.number_of_edges()}_D.{nx.density(G):.3f}_seedused.{SEED}.csv")


# Save network stats
analyzer = NetworkAnalyzer()
rows = {}
for name, G in networks.items():
    rows[name] = analyzer.compute_stats(G)
df = pd.DataFrame(rows).T
df.index.name = "Network_Type"
df.to_csv(NETWORK_DIR / f"Exp{Exp_num}_Network_stats_seed{SEED}.csv")


# Save network plots
fig, axes = plt.subplots(2, 4, figsize=(22, 12))
layout_map = {"Spatial_RGG": "spatial"}
color_attr_map = {
    "SBM": "block",
    "Core_Periphery": "role",}

axes_flat = axes.flatten()
for ax, (name, G) in zip(axes_flat, networks.items()):
    analyzer.plot_signed_network(G
                                 , title=name
                                 , layout=layout_map.get(name, "spring")
                                 , ax=ax
                                 , node_color_by=color_attr_map.get(name)
                                 )
# Remove unused axis
for ax in axes_flat[len(networks):]:
    ax.remove()
plt.savefig(NETWORK_DIR / f"Exp{Exp_num}_AllNetworks_seed{SEED}.png", dpi=200, bbox_inches='tight')
plt.close()