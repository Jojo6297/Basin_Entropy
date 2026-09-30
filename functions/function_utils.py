import random
import numpy as np
import pandas as pd
import networkx as nx
from collections import Counter
from itertools import *
from scipy.stats import pearsonr, spearmanr
from typing import List, Literal

from math import comb
from scipy.special import gammaln


class BaseFunctions:
    """
    Description: Basic functions used in the script.

    Parameters:
        n_species (int): Number of nodes/species to initialize the network.
    """

    def __init__(self, n_species:int, tot_edges:int, ba_edge:int=None):
        self.n_species = n_species
        self.ba_edge = ba_edge
        self.tot_edges = tot_edges

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def generate_initial_conditions(self, num_vectors:int=5000) -> pd.DataFrame:
        """
        Description: If size of the network <= 16, creates all possible binary vectors of length <n_species> 
            else creates <num_vectors> binary vectors of length <n_species>.

        Parameters:
            num_vectors (int): number of unique initial vectors  if n_species > 16 (default: 5000).

        Returns:
            pd.DataFrame: DataFrame of shape (n_species, 2^(n_species) or num_vectors) where each column is a binary vector representing initial conditions.
        """
        if self.n_species <= 16:
            df1 = pd.DataFrame(product([0,1],repeat=self.n_species), columns= range(self.n_species)).T
            #df1 = df1.loc[:,1:]
            df1.columns = range(df1.shape[1])
            return df1

        else:
            seen = set()
            max_attempts = num_vectors * 10
            attempts = 0
            while len(seen) < num_vectors:
                if attempts >= max_attempts:
                    raise RuntimeError(f"Could not generate {num_vectors} unique vectors after {max_attempts} attempts. Try reducing num_vectors or n_species.")
                vec = tuple(random.choices([0, 1], k=self.n_species))
                seen.add(vec)
                attempts += 1

            return pd.DataFrame(sorted(list(seen)), columns= range(self.n_species)).T

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def generate_initial_network(self, net_type:Literal["ER", "BA"]="ER") -> np.array:
        """
        Description: Generate a network (Erdos-Renyi or Barabasi-Albert) for a given number of nodes and edges.

        Parameters:
            net_type (str): Type of network to create.
                            Possible options: {"BA", "ER"}
                            default: "ER"

        Returns:
            np.array: Network adjacency matrix
        """
        while True:
            # Barabasi Albert
            if net_type == 'BA':
                G = nx.barabasi_albert_graph(self.n_species, m=self.ba_edge) #, seed = seed1)
                if nx.is_connected(G) == True:
                    break
                else:
                    print('Unconnected network generated, trying to create a connected BA graph...')
                    continue

            # Erdos Renyi
            else:
                G = nx.gnm_random_graph(self.n_species, self.tot_edges, directed=False) #, seed = seed1)
                if nx.is_connected(G) == True:
                    break
                else:
                    print('Unconnected network generated, trying to create a connected ER graph...')
                    continue
        adj = nx.to_numpy_array(G)

        return adj
    
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def find_attractor_state(self, netw_interaction_mat:pd.DataFrame, initial_state:pd.Series) -> list:
        """
        Description: Find attarctor from an initial Boolean state of the network.

        Parameters:
            netw_interaction_mat (pd.DataFrame): Interaction matrix of the undirected signed network (contains: 0,1,-1).
            initial_state (pd.series): Boolean initial state.

        Returns:
            list: Attractor state (asymptotic or first cyclic) for the given initial state.
        """
        store_states = []
        while True:
            new_state = [None]*len(initial_state)
            product_state = np.dot(netw_interaction_mat, initial_state)
            initial_state = list(initial_state)
            store_states.append(initial_state)

            new_state = [1 if product_state[i] > 0
                            else initial_state[i] if product_state[i] == 0
                                else 0 for i in range(self.n_species)]

            # Asymptotic attractor
            if initial_state == new_state:
                break

            # First cyclic attractor
            elif new_state in store_states:
                break

            # Continue
            else:
                initial_state = new_state

        return (new_state)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def generate_attractors(self, initial_states_df:pd.DataFrame, netw_interaction_mat:pd.DataFrame) -> list:
        """
        Description: Find attarctor from an initial Boolean state of the network.

        Parameters:
            initial_states_df (pd.DataFrame): Dataframe with Boolean initial states.
            netw_interaction_mat (pd.DataFrame): Interaction matrix of the undirected signed network (contains: 0,1,-1).

        Returns:
            list: list of attractors for chosen initial states
        """
        store_attractors = []

        for col in initial_states_df.columns:
            one_state = initial_states_df[col]
            attractor_state = self.find_attractor_state(netw_interaction_mat, one_state)
            store_attractors.append(attractor_state)

        return (store_attractors)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def calculate_basin_entropy(self, attractor_list:list) -> float:
        """
        Description: 

        Parameters:
            attractor_list (list): List of attractors for which basin entropy needs to be calculated.

        Returns:
            float: basin entropy
        """
        counts = Counter(tuple(a) for a in attractor_list)
        n = len(attractor_list)
        if n == 0:
            return 0.0
        
        x = np.array(list(counts.values()), dtype=int)
        if len(x) <= 1:
            return 0.0

        # Observed basin entropy
        p = x / n
        H_obs = -np.sum(p * np.log(p))
        
        return float(H_obs)


    '''def calculate_basin_entropy_normalized(self, attractor_list:list) -> float:
            """
            Description: 
    
            Parameters:
                attractor_list (list): List of attractors for which basin entropy needs to be calculated.
    
            Returns:
                float: Basin entropy
            """
            unique_attractors = Counter([tuple(i) for i in attractor_list])
            basin_sorted_unique_attractors = {k:v for k,v in sorted(unique_attractors.items(), key=lambda x:x[1], reverse=True)}
            Attractor_info = pd.DataFrame(basin_sorted_unique_attractors.items(), columns = ['Attractor', 'Basin Size'])
            Attractor_info['Basin Weight'] = Attractor_info['Basin Size'] / len(attractor_list)
    
            if Attractor_info.shape[0] > 1:
                basin_entropy = np.exp(-np.sum(Attractor_info['Basin Weight'] * np.log(Attractor_info['Basin Weight']))) / (np.log(Attractor_info.shape[0]))
            else:
                basin_entropy = 0
    
            return basin_entropy'''

    '''def calculate_basin_entropy_normalized(self, attractor_list: list, normalize_coverage: bool = False,
                             target_coverage: float = None) -> float:
        """
        Parameters:
            attractor_list (list):    list of attractors (each a tuple/list)
            normalize_coverage (Boolean): if True, return coverage-standardized entropy
            target_coverage:   C* to standardize at; if None, uses estimated coverage
        Returns:
            float: basin entropy (optionally coverage-standardized)
        """
        unique_attractors = Counter([tuple(i) for i in attractor_list])
        basin_sorted = {k: v for k, v in sorted(unique_attractors.items(), key=lambda x: x[1], reverse=True)}
        Attractor_info = pd.DataFrame(basin_sorted.items(), columns=['Attractor', 'Basin Size'])
        n = len(attractor_list)
        Attractor_info['Basin Weight'] = Attractor_info['Basin Size'] / n

        if Attractor_info.shape[0] <= 1:
            return 0.0

        # Raw entropy
        H = -np.sum(Attractor_info['Basin Weight'] * np.log(Attractor_info['Basin Weight']))

        if not normalize_coverage:
            return H

        # ----------------------------------------------------------------
        # Coverage-based normalization (Good-Turing estimate)
        # ----------------------------------------------------------------
        f1 = (Attractor_info['Basin Size'] == 1).sum()  # singletons
        C_hat = 1 - (f1 / n)                             # estimated coverage

        C_star = target_coverage if target_coverage is not None else C_hat

        if C_hat <= 0 or C_hat >= 1 or C_star <= 0 or C_hat >= 1:
            return H  # fallback if coverage estimate is degenerate

        # Scale weights to target coverage C*
        # Adjust singleton probability mass proportionally
        weights = Attractor_info['Basin Weight'].values.copy()
        
        if C_star < C_hat:
            # Rarefy: scale down by coverage ratio
            scale = C_star / C_hat
            weights = weights * scale
            # remaining mass 1-C_star is unobserved — contributes 0 to H
        else:
            # Extrapolate: redistribute unseen mass proportionally
            scale = C_star / C_hat
            weights = np.minimum(weights * scale, 1.0)
            weights = weights / weights.sum()  # renormalize

        # Entropy at C*
        w = weights[weights > 0]
        H_std = -np.sum(w * np.log(w))

        return H_std'''


    def log_comb(self, n, k):
        if k < 0 or k > n:
            return -np.inf
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


    def calculate_basin_entropy_normalized(self, attractor_list: list, normalize_coverage: bool = False
                                           , target_coverage: float = None, n_reps: int = 1000) -> float:
        """
        Parameters:
            attractor_list (list):    list of attractors (each a tuple/list)
            normalize_coverage (Boolean): if True, return coverage-standardized entropy
            target_coverage:   C* to standardize at; if None, uses estimated coverage
            n_reps: number of replicates in monte carlo simulation
        Returns:
            float: basin entropy (optionally coverage-standardized)
        """
        counts = Counter(tuple(a) for a in attractor_list)
        n = len(attractor_list)
        if n == 0:
            return 0.0
        
        x = np.array(list(counts.values()), dtype=int)
        if len(x) <= 1:
            return 0.0

        # Observed basin entropy
        p = x / n
        H_obs = -np.sum(p * np.log(p))
        if not normalize_coverage:
            return float(H_obs)

        # Coverage estimation (Chao-Shen improved Good-Turing)
        f1, f2 = np.sum(x == 1), np.sum(x == 2)
        if f1 == 0:
            C_hat = 1.0
        elif f2 == 0:
            C_hat = 1.0 - f1 / n
        else:
            C_hat = 1.0 - (f1 / n) * ((n - 1) * f1 / ((n - 1) * f1 + 2 * f2))
        C_hat = float(np.clip(C_hat, 0.0, 1.0))

        if target_coverage is None:
            return float(H_obs)

        C_star = float(target_coverage)
        if C_star == 0:
            return float(H_obs)
        
        if not (0 <= C_star <= 1):
            raise ValueError("target_coverage must be in [0, 1].")

        if C_star > C_hat: raise ValueError(f"target_coverage={C_star:.4f} > observed coverage={C_hat:.4f}. Extrapolation not supported.")

        # Vectorized rarefied coverage function (log-space)
        def coverage_rarefied(m):
            if m == 0:
                return 0.0
            log_denom = self.log_comb(n, m)
            n_minus_x = n - x

            log_nums = np.where(n_minus_x >= m,
                gammaln(n_minus_x + 1) - gammaln(np.maximum(n_minus_x - m, 0) + 1) - gammaln(m + 1), -np.inf)
            
            p_detect = np.where(n_minus_x >= m, 1.0 - np.exp(log_nums - log_denom), 1.0)

            return float(np.sum((x / n) * p_detect))

        # Find m* closest to C_star
        m_values = np.arange(1, n + 1)
        coverages = np.array([coverage_rarefied(m) for m in m_values])
        m_star = int(m_values[np.argmin(np.abs(coverages - C_star))])

        if m_star == n:
            return float(H_obs)

        # Monte Carlo rarefied entropy at m*
        rng = np.random.default_rng(12345)
        labels = np.repeat(np.arange(len(x)), x)
        entropy_values = []
        for _ in range(n_reps):
            sampled = rng.choice(labels, size=m_star, replace=False)
            q = np.bincount(sampled, minlength=len(x))
            q = q[q > 0] / m_star
            entropy_values.append(-np.sum(q * np.log(q)))

        return float(np.mean(entropy_values))


class ExtraFunctions:
    """
    Description: Extra functions used in the script.
    """

    def __init__(self):
        pass

    def remove_duplicate_dataframes(self, df_list) -> list:
        seen = set()
        unique_dfs = []

        for df in df_list:
            # Convert to a hashable representation: bytes of the DataFrame
            df_hash = pd.util.hash_pandas_object(df, index=True).values.tobytes()
            
            if df_hash not in seen:
                seen.add(df_hash)
                unique_dfs.append(df)

        return unique_dfs


    # Finding Jaccard index
    def Jaccard(self, li1, li2) -> float:
        ''' takes lists of tuples and returns Jaccard index of the two lists'''
        intersection = set.intersection(set(li1), set(li2))
        union = set.union(set(li1), set(li2))
        if len(union) == 0:
            return 1
        else:
            return(len(intersection)/len(union))


    def sig_correlation(self, x:list, y:list, alpha=0.05) -> float:
        '''takes two lists, finds pearson and spearman correlation and keep the highest significant correlation of the two'''
        pear = pearsonr(x, y)
        spear = spearmanr(x, y)

        if pear.pvalue >= alpha or spear.pvalue >= alpha:
            corr = np.nan
        elif (pear.pvalue < alpha and spear.pvalue < alpha) and (pear.statistic < 0 and spear.statistic < 0):
            corr = min(pear.statistic, spear.statistic)
        else:
            corr = max(pear.statistic, spear.statistic)

        return corr
    

    def sig_correlation_of_dfs(self, df1, df2) -> float:
        '''takes two pandas dataframes, finds pearson and spearman correlation and keep the highest significant correlation of the two'''
        flat_df1 = df1.values.flatten()
        flat_df1 = [flat_df1[i] for i in range(len(flat_df1)) if i not in range(0,len(flat_df1),df1.shape[0]+1)]
        flat_df2 = df2.values.flatten()
        flat_df2 = [flat_df2[i] for i in range(len(flat_df2)) if i not in range(0,len(flat_df2),df2.shape[0]+1)]

        return self.sig_correlation(flat_df1, flat_df2)


    def sig_correlation_of_uppertri_dfs(self, df1, df2, alpha=0.05):
        # Extract upper triangle indices
        idx = np.triu_indices(df1.shape[0], k=1)
        
        v1 = df1.values[idx].astype(float)
        v2 = df2.values[idx].astype(float)
        
        # Mask where either has nan
        mask = ~(np.isnan(v1) | np.isnan(v2))
        
        if mask.sum() < 2:
            return np.nan
        
        return self.sig_correlation(v1[mask], v2[mask])

        
    def cross_corr(self, df1, df2, alpha=0.05):
        '''takes two pandas dataframes, return max(pearson, spearman) significant correlation between the columns of both dfs and returns corr_df'''
        corr_df = pd.DataFrame(index=df1.columns, columns=df2.columns, dtype=float)
        for c1 in df1.columns:
            for c2 in df2.columns:
                x = df1[c1]
                y = df2[c2]
                mask = x.notna() & y.notna()
                if mask.sum() < 3:  # not enough points to compute meaningfully
                    corr_df.loc[c1, c2] = np.nan
                    continue
                corr_df.loc[c1, c2] = self.sig_correlation(x[mask], y[mask], alpha=alpha)
        return corr_df


    def zigzag_sort(self, lst) -> list:
        ''' sorts the list [a,b,c,d,e,f,g] to [a,g,b,f,c,e,d] '''
        result = []
        left, right = 0, len(lst) - 1
        
        while left <= right:
            if left == right:
                result.append(lst[left])
            else:
                result.append(lst[left])
                result.append(lst[right])
            left += 1
            right -= 1
        
        return result
    

    def convert_unsigned_network_to_edgelist(self, unsigned_adj:np.array) -> tuple:
        ''' Inputs the adjacency matrix of an unsigned network and outputs a tuple of upper triangle of the adjacency and 
            a list of undirected edges of the network'''
        Adj_upper = pd.DataFrame(np.triu(unsigned_adj, k = 0))
        mask = (Adj_upper == 1)
        stacked = mask.stack()
        index_list = stacked[stacked].index.tolist()

        return (Adj_upper, index_list)
    

    def convert_signed_network_to_edgelist(self, signed_adj:np.array) -> tuple:
        ''' Inputs the adjacency matrix of a signed network and outputs a tuple of lists of positive and negative 
            undirected edges of the network'''
        Adj_upper = pd.DataFrame(np.triu(signed_adj, k = 0))
        pos_mask = (Adj_upper == 1)
        neg_mask = (Adj_upper == -1)
        pos_stacked = pos_mask.stack()
        neg_stacked = neg_mask.stack()
        pos_index = pos_stacked[pos_stacked].index.tolist()
        neg_index = neg_stacked[neg_stacked].index.tolist()
        return (pos_index, neg_index)

    def binarize_df(self, df:pd.DataFrame) -> pd.DataFrame:
        return (df.fillna(0) != 0).astype(int)