import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# =========================================================
# CLASS 1: NETWORK GENERATION
# =========================================================
class SignedNetworkGenerator:
    def __init__(self, n_nodes: int, target_density: float, seed: int, seed_step: int = 997, max_tries: int = 50):
        self.n = n_nodes
        self.target_density = target_density
        self.base_seed = seed
        self.seed_step = seed_step
        self.max_tries = max_tries

    # ---------------------------
    # Sign assignment (50/50)
    # ---------------------------
    def assign_random_signs(self, G, seed):
        rng = np.random.default_rng(seed)
        edges = list(G.edges())

        n_edges = len(edges)
        n_pos = n_edges // 2

        signs = np.array([1] * n_pos + [-1] * (n_edges - n_pos))
        rng.shuffle(signs)

        for (u, v), s in zip(edges, signs):
            G[u][v]["sign"] = int(s)

        return G

    # ---------------------------
    # Connectivity wrapper
    # ---------------------------
    def _make_connected(self, generator_fn):
        for i in range(self.max_tries):
            seed = self.base_seed + i * self.seed_step
            G = generator_fn(seed)

            if nx.is_connected(G):
                G.graph["seed_used"] = seed
                return self.assign_random_signs(G, seed)

        raise RuntimeError("Could not find a connected graph")

    # ---------------------------
    # Generators (NO signs here)
    # ---------------------------
    def _gen_er(self, seed):
        return nx.erdos_renyi_graph(n=self.n, p=self.target_density, seed=seed)

    def _gen_ba(self, seed, m=3):
        return nx.barabasi_albert_graph(n=self.n, m=m, seed=seed)

    def _gen_ws(self, seed, k=6, p=0.3):
        return nx.watts_strogatz_graph(n=self.n, k=k, p=p, seed=seed)

    def _gen_regular(self, seed, d=5):
        return nx.random_regular_graph(d=d, n=self.n, seed=seed)

    def _gen_sbm(self, seed, n_blocks=4, p_in=0.85, p_out=0.25):
        sizes = [self.n // n_blocks] * n_blocks
        for i in range(self.n - sum(sizes)):
            sizes[i] += 1

        probs = [
            [p_in if i == j else p_out for j in range(n_blocks)]
            for i in range(n_blocks)
        ]

        G = nx.stochastic_block_model(sizes, probs, seed=seed)

        # block labels
        block_map, node_id = {}, 0
        for b, size in enumerate(sizes):
            for _ in range(size):
                block_map[node_id] = b
                node_id += 1

        nx.set_node_attributes(G, block_map, "block")
        return G

    def _gen_spatial(self, seed):
        best_r, best_diff = None, None

        for r in np.arange(0.15, 0.6, 0.01):
            G_try = nx.random_geometric_graph(self.n, r, seed=seed)
            diff = abs(nx.density(G_try) - self.target_density)

            if best_diff is None or diff < best_diff:
                best_diff, best_r = diff, r

        G = nx.random_geometric_graph(self.n, best_r, seed=seed)
        G.graph["radius_used"] = best_r
        return G

    def _gen_core_periphery(self, seed, core_size=5, p_core=0.95, p_periphery=0.15, p_core_periphery=0.55):
        rng = np.random.default_rng(seed)

        G = nx.Graph()
        G.add_nodes_from(range(self.n))

        core = list(range(core_size))
        periphery = list(range(core_size, self.n))

        for i in range(len(core)):
            for j in range(i + 1, len(core)):
                if rng.random() < p_core:
                    G.add_edge(core[i], core[j])

        for i in range(len(periphery)):
            for j in range(i + 1, len(periphery)):
                if rng.random() < p_periphery:
                    G.add_edge(periphery[i], periphery[j])

        for c in core:
            for p in periphery:
                if rng.random() < p_core_periphery:
                    G.add_edge(c, p)

        role_map = {
            n: ("core" if n in core else "periphery")
            for n in G.nodes()
        }
        nx.set_node_attributes(G, role_map, "role")

        return G

    # ---------------------------
    # Public API
    # ---------------------------
    def build_all_networks(self):
        generators = {
            "ER": self._gen_er,
            "BA": self._gen_ba,
            "WS": self._gen_ws,
            "Regular": self._gen_regular,
            "SBM": self._gen_sbm,
            "Spatial_RGG": self._gen_spatial,
            "Core_Periphery": self._gen_core_periphery,
        }

        networks = {}
        adjacency = {}
        for name, fn in generators.items():
            G = self._make_connected(fn)
            networks[name] = G

            # Signed adjacency matrix: A[i,j] = sign of edge (0 if no edge)
            A = nx.to_numpy_array(G, weight=None)  # unsigned 0/1 base
            signed_A = np.zeros_like(A)
            for u, v, d in G.edges(data=True):
                signed_A[u, v] = d['sign']
                signed_A[v, u] = d['sign']
            adjacency[name] = pd.DataFrame(signed_A)

        return networks, adjacency

# =========================================================
# CLASS 2: ANALYSIS + PLOTTING
# =========================================================
class NetworkAnalyzer:
    # ----------------------------------------------------------------------
    # NODF (Nestedness metric based on Overlap and Decreasing Fill)
    # Applied to the plain (unsigned) adjacency matrix
    # Standard bipartite-style NODF, applied to the symmetric adjacency
    # matrix by treating it identically for rows and columns.
    # ----------------------------------------------------------------------
    def compute_nodf(self, G):
        nodes = sorted(G.nodes(), key=lambda x: G.degree(x), reverse=True)
        A = nx.to_numpy_array(G, nodelist=nodes)
        n = A.shape[0]

        def nodf_side(M):
            total, count = 0.0, 0
            degs = M.sum(axis=1)

            for i in range(n):
                for j in range(i + 1, n):
                    di, dj = degs[i], degs[j]
                    if di == dj or di == 0 or dj == 0:
                        continue

                    count += 1
                    stronger, weaker = (i, j) if di > dj else (j, i)

                    shared = np.sum(
                        (M[stronger] > 0) & (M[weaker] > 0)
                    )
                    total += shared / min(degs[stronger], degs[weaker])

            return (total / count * 100) if count > 0 else 0.0

        return (nodf_side(A) + nodf_side(A.T)) / 2

    # ----------------------------------------------------------------------
    # Edge-wise shared partners: for each edge (u,v), count common neighbors.
    # Reported as the MEAN over all edges (comparable across networks with
    # different edge counts).
    # ----------------------------------------------------------------------
    def compute_mean_esp(self, G):
        vals = [
            len(set(G.neighbors(u)) & set(G.neighbors(v)))
            for u, v in G.edges()
        ]
        return float(np.mean(vals)) if vals else 0.0

    # ----------------------------------------------------------------------
    # Compute all 7 statistics for a single network
    # ----------------------------------------------------------------------
    def compute_stats(self, G):
        degrees = np.array([d for _, d in G.degree()])

        triangles = sum(nx.triangles(G).values()) // 3
        sum_sq_degree = int(np.sum(degrees ** 2))

        # Geodesic distance: sum of shortest path lengths over all unique pairs
        lengths = dict(nx.all_pairs_shortest_path_length(G))
        sum_geodesic = sum(
            lengths[u][v] for u in lengths for v in lengths[u] if u < v
        )

        assortativity = nx.degree_assortativity_coefficient(G)
        if np.isnan(assortativity):
            assortativity = 0.0

        communities = nx.community.louvain_communities(G, seed=42)
        modularity = nx.community.modularity(G, communities)

        return {
            "Triangles": triangles,
            "Sum_Sq_Degree": sum_sq_degree,
            "Sum_Geodesic_Distance": sum_geodesic,
            "Mean_Edgewise_Shared_Partners": self.compute_mean_esp(G),
            "Nestedness_NODF": self.compute_nodf(G),
            "Assortativity": assortativity,
            "Modularity_Louvain": modularity,
        }

    # ---------------------------
    # Plot
    # ---------------------------
    def plot_signed_network(self, G, seed=42, title="Signed Network", layout="spring", ax=None, node_color_by=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))

        if layout == "spring":
            pos = nx.spring_layout(G, seed=seed)
        elif layout == "circular":
            pos = nx.circular_layout(G)
        elif layout == "spatial" and 'pos' in next(iter(G.nodes(data=True)))[1]:
            pos = nx.get_node_attributes(G, 'pos')
        else:
            pos = nx.spring_layout(G, seed=seed)

        pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('sign', 1) == 1]
        neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('sign', 1) == -1]

        # Node coloring (optional, e.g. by block/cluster attribute)
        if node_color_by and nx.get_node_attributes(G, node_color_by):
            groups = nx.get_node_attributes(G, node_color_by)
            unique_vals = sorted(set(groups.values()), key=str)
            val_to_idx = {v: i for i, v in enumerate(unique_vals)}
            cmap = plt.cm.tab10
            node_colors = [cmap(val_to_idx[groups[n]] % 10) for n in G.nodes()]
        else:
            node_colors = "steelblue"

        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                                node_size=450, edgecolors="black", ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=9, font_color="white", ax=ax)

        nx.draw_networkx_edges(G, pos, edgelist=pos_edges, edge_color="forestgreen",
                                width=2.0, style="solid", ax=ax, label="Positive (+)")
        nx.draw_networkx_edges(G, pos, edgelist=neg_edges, edge_color="crimson",
                                width=2.0, style="dashed", ax=ax, label="Negative (-)")

        ax.set_title(f"{title}\n(N={G.number_of_nodes()}, "
                    f"E={G.number_of_edges()}, density={nx.density(G):.2f})")
        ax.axis("off")

        # Custom legend
        legend_elems = [
            Line2D([0], [0], color="forestgreen", lw=2, label="Positive edge"),
            Line2D([0], [0], color="crimson", lw=2, linestyle="dashed", label="Negative edge"),
        ]
        ax.legend(handles=legend_elems, loc="lower left", fontsize=8, frameon=True)

        return ax