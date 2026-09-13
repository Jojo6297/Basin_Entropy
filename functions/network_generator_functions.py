import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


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
    def _make_connected(self, generator_fn):
        for i in range(self.max_tries):
            seed = self.base_seed + i * self.seed_step
            G = generator_fn(seed)

            if nx.is_connected(G):
                G.graph["seed_used"] = seed
                return self.assign_random_signs(G, seed)

        raise RuntimeError("Could not find a connected graph")

    # ---------------------------
    # Generators (NO signs yet)
    def _gen_er(self, seed):
        n_edges = round( self.target_density * (self.n * (self.n - 1) / 2) )
        return nx.gnm_random_graph(n=self.n, m=n_edges, seed=seed)

    def _gen_ba(self, seed, m=3): #At n=16, m=3: 3*(16-3) = 39 edges -> density = 39/120 ~ 0.325
        return nx.barabasi_albert_graph(n=self.n, m=m, seed=seed)

    def _gen_ws(self, seed, p=0.22):
        k = round(self.target_density * (self.n - 1)) + 1
        return nx.watts_strogatz_graph(n=self.n, k=k, p=p, seed=seed)

    def _gen_sbm(self, seed, n_blocks=3, p_in=0.85, p_out=0.15):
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

    def build_all_networks(self):
        generators = {
            "ER": self._gen_er,
            "BA": self._gen_ba,
            "WS": self._gen_ws,
            "SBM": self._gen_sbm,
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


# CLASS 2: ANALYSIS + PLOTTING
# =========================================================
class NetworkAnalyzer:

    # ----------------------------------------------------------------------
    # Compute unsigned statistics for a single network
    def compute_stats(self, G):
        # Canonicalise edge order for reproducibility (Louvain)
        G = nx.Graph(sorted(G.edges(data=True)))

        degrees = np.array([d for _, d in G.degree()])
        sum_sq_degree = int(np.sum(degrees ** 2))

        # Geodesic distance: sum of shortest path lengths over all unique pairs
        lengths = dict(nx.all_pairs_shortest_path_length(G))
        sum_geodesic = sum(
            lengths[u][v] for u in lengths for v in lengths[u] if u < v
        )

        triangles = sum(nx.triangles(G).values()) // 3

        clustering = nx.average_clustering(G)

        assortativity = nx.degree_assortativity_coefficient(G)
        if np.isnan(assortativity):
            assortativity = 0.0

        communities = nx.community.louvain_communities(G, seed=42)
        modularity = nx.community.modularity(G, communities)

        return {
            "Sum_Sq_Degree": sum_sq_degree,
            "Sum_Geodesic_Distance": sum_geodesic,
            "Sum_Triangles": triangles,
            "Avg_Clustering": clustering,
            "Degree_Assortativity": assortativity,
            "Modularity_Louvain": modularity,
        }

    # ----------------------------------------------------------------------
    # Signed degree: mean absolute difference between positive and negative degree across nodes.
    def compute_signed_degree_asymmetry(self, G):
        values = []

        for node in G.nodes():
            positive = sum( 1 for nbr in G.neighbors(node) if G[node][nbr].get("sign", 1) == 1 )
            negative = sum( 1 for nbr in G.neighbors(node) if G[node][nbr].get("sign", 1) == -1 )
            values.append(abs(positive - negative))

        return float(np.mean(values)) if values else 0.0

    # ----------------------------------------------------------------------
    # Signed modularity: positive edges favor within-community links, negative edges favor between-community links.
    def compute_signed_modularity(self, G):
        if G.number_of_edges() == 0:
            return 0.0

        communities = nx.community.louvain_communities(G, seed=42)
        community_id = {node: i for i, comm in enumerate(communities) for node in comm}

        k_pos = {node: sum(1 for nbr in G.neighbors(node) if G[node][nbr].get("sign", 1) == 1) for node in G.nodes()}
        k_neg = {node: sum(1 for nbr in G.neighbors(node) if G[node][nbr].get("sign", 1) == -1) for node in G.nodes()}

        m_pos = sum(k_pos.values()) / 2
        m_neg = sum(k_neg.values()) / 2

        if m_pos == 0 or m_neg == 0:
            return 0.0

        q = 0.0
        for u in G.nodes():
            for v in G.nodes():
                if community_id[u] != community_id[v]:
                    continue

                positive_term = (
                    (1 if G.has_edge(u, v)
                        and G[u][v].get("sign", 1) == 1 else 0)
                    - (k_pos[u] * k_pos[v]) / (2 * m_pos)
                )

                negative_term = (
                    (1 if G.has_edge(u, v)
                        and G[u][v].get("sign", 1) == -1 else 0)
                    - (k_neg[u] * k_neg[v]) / (2 * m_neg)
                )

                q += positive_term - negative_term

        return q / (2 * (m_pos + m_neg))

    # ----------------------------------------------------------------------
    # Compute the signed statistics for a single network.
    def compute_signed_stats(self, G):
        # Canonicalise edge order
        G = nx.Graph(sorted(G.edges(data=True)))

        signed_clustering = nx.average_clustering(G, weight="sign")

        return {
            "Avg_Signed_Degree_Asymmetry": self.compute_signed_degree_asymmetry(G),
            "Avg_Signed_Clustering": signed_clustering,
            "Signed_Modularity_Louvain": self.compute_signed_modularity(G),
        }

    # ---------------------------
    # Plot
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
