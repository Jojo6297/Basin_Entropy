import pandas as pd
import numpy as np
import math
import itertools
from itertools import combinations
from scipy.sparse import csr_matrix

class DiversityMetricsCalculator:
    """
    Study-Level Diversity Metrics
    ===========================================================
    Calculates 9 diversity measures on a per-study basis from a taxon-by-sample abundance table/attractor table.

    Metrics computed
    ----------------
    Alpha (per-sample alpha):
        1.  q0D - Hill q=0  (Species Richness)
        2.  q1D - Hill q=1  (Shannon Effective Diversity)
        3.  q2D - Hill q=2  (Simpson Effective Diversity)

    Gamma (pooled samples):
        4.  q0D - Hill q=0  (Pooled Species Richness)
        5.  q1D - Hill q=1  (Pooled Shannon Effective Diversity)
        6.  q2D - Hill q=2  (Pooled Simpson Effective Diversity)
    
    Beta (one value per study):
        7.  Whittaker_b - Whittaker multiplicative beta q=0
        8.  Jost_beta   - Multiplicative beta diversity for q=1
        9.  Baselga_MultisiteSor - Multisite Sorensen
    """

    def __init__(self):
        pass

    # ── Helper: per-sample relative abundances ────────────────────────────────────

    def to_relative(self, col: pd.Series) -> np.ndarray:
        """Convert a column of raw abundances to relative (sum-to-1) proportions.
        Zeros stay zero."""
        total = col.sum()
        if total == 0:
            return np.zeros(len(col))
        return col.values / total

    # ── Alpha diversity (per sample) ─────────────────────────────────────────────

    def hill_q0(self, p: np.ndarray) -> float:
        """Species richness: number of taxa with p > 0."""
        return float(np.sum(p > 0))


    def hill_q1(self, p: np.ndarray) -> float:
        """
        Shannon effective diversity: exp(H').  Returns 0 if all p=0.
        So q1 = 5.3 means: this community is as diverse and unpredictable as a perfectly even community of 5.3 taxa, even if the actual richness (q0) is 50.
        """
        p = p[p > 0]
        if len(p) == 0:
            return 0.0
        H = -np.sum(p * np.log(p))
        return math.exp(H)


    def hill_q2(self, p: np.ndarray) -> float:
        """
        Simpson effective diversity: 1 / sum(p^2).  Returns 0 if all p=0.
        So sum(p^2) is large when one taxon dominates, and small when abundances are spread evenly. Taking the reciprocal flips this: high dominance → low diversity.
        The output is the effective number of equally abundant taxa represented by the community's Simpson concentration.
        """
        p = p[p > 0]
        if len(p) == 0:
            return 0.0
        return 1.0 / np.sum(p ** 2)


    def alpha_per_sample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame of per-sample alpha diversity (q0, q1, q2)."""
        records = []
        for col in df.columns:
            p = self.to_relative(df[col])
            records.append({
                "sample": col,
                "q0D_richness": self.hill_q0(p),
                "q1D_shannon_eff": self.hill_q1(p),
                "q2D_simpson_eff": self.hill_q2(p),
            })
        return pd.DataFrame(records).set_index("sample")

    # ── Gamma diversity (study-level pooled) ──────────────────────────────────────

    def gamma_diversity(self, df: pd.DataFrame) -> dict:
        """
        Compute gamma diversity from the pooled community (sum across samples, then renormalise to relative abundance).
        Returns Hill q=0, 1, 2.
        """

        df = df.loc[:, df.sum(axis=0) > 0]
        if df.shape[1] == 0:
            return {
                "gamma_q0": np.nan,
                "gamma_q1": np.nan,
                "gamma_q2": np.nan,
            }

        pooled = df.sum(axis=1)          # sum counts/abundances across samples
        p = self.to_relative(pooled)
        return {
            "gamma_q0": self.hill_q0(p),
            "gamma_q1": self.hill_q1(p),
            "gamma_q2": self.hill_q2(p),
        }


    # ── Beta diversity (study-level) ──────────────────────────────────────────────

    def whittaker_beta(self, df: pd.DataFrame) -> float:
        """
        Whittaker (1960) multiplicative beta: S_T / mean(S_i).
        Presence/absence version (q=0).
        """

        si = [(df[c] > 0).sum() for c in df.columns]
        mean_si = np.mean(si)
        s_total = (df.sum(axis=1) > 0).sum()   # gamma richness
        if mean_si == 0:
            return float("nan")

        beta_w = s_total / mean_si
        return beta_w

    def jost_beta_q1(self, df: pd.DataFrame) -> float:
        """
        Jost (2007) multiplicative beta diversity for Hill q=1.
        For equally weighted communities:
            beta = gamma / alpha
        where alpha is the exponential of the mean Shannon entropy across samples, 
        and gamma is the Shannon effective diversity of the pooled community.

        Returns:
            float: Jost beta diversity (effective number of distinct communities).
        """
        # Keep only non-empty samples
        df = df.loc[:, df.sum(axis=0) > 0]
        if df.shape[1] < 1:
            return np.nan
        
        # Relative abundance within each sample
        p_samples = [self.to_relative(df[c]) for c in df.columns]

        # Shannon entropy of each sample
        H_alpha = []
        for p in p_samples:
            p = p[p > 0]
            if len(p) == 0:
                H_alpha.append(0.0)
            else:
                H_alpha.append(-np.sum(p * np.log(p)))

        # Jost alpha diversity:
        # exp(mean Shannon entropy), i.e. geometric mean of q=1 diversity
        D_alpha = math.exp(np.mean(H_alpha))

        if D_alpha == 0:
            return float("nan")

        # Gamma diversity:
        # equally weighted pooled relative-abundance distribution
        pooled_p = np.mean(np.column_stack(p_samples), axis=1)

        pooled_p = pooled_p[pooled_p > 0]
        H_gamma = -np.sum(pooled_p * np.log(pooled_p + 1e-12))
        D_gamma = math.exp(H_gamma)

        return D_gamma / D_alpha

    def baselga_multisite_sorensen(self, df: pd.DataFrame) -> float:
        """
        Baselga, A. (2010). Partitioning the turnover and nestedness components of beta diversity. Global Ecology and Biogeography, 19, 134-143. Equation (5).
        Parameters:
                    df: pd.DataFrame Rows = taxa/species 
        Returns:
                    float: Baselga multisite Sørensen dissimilarity (beta_SOR), ranging from 0 to 1.
        """
        # Convert abundances to presence/absence
        presence = df.to_numpy() > 0
        n_sites = presence.shape[1]

        if n_sites < 2:
            return float("nan")

        # Richness of each site and total richness
        site_richness = presence.sum(axis=0)
        total_richness = presence.any(axis=1).sum()

        # Multisite equivalent of a
        a = site_richness.sum() - total_richness

        # Sum of the pairwise matching components
        bc = 0.0

        for i in range(n_sites):
            for j in range(i + 1, n_sites):
                b_ij = np.sum(presence[:, i] & ~presence[:, j])
                b_ji = np.sum(presence[:, j] & ~presence[:, i])

                bc += min(b_ij, b_ji) + max(b_ij, b_ji)

        denominator = 2 * a + bc

        if denominator == 0:
            return 0.0

        return bc / denominator