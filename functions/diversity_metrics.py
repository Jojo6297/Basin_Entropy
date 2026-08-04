import pandas as pd
import numpy as np
import math
import itertools


class DiversityMetricsCalculator:
    """
    Study-Level Diversity Metrics
    ===========================================================
    Calculates 7 diversity measures on a per-study basis from a taxon-by-sample abundance table/attractor table.

    Metrics computed
    ----------------
    Alpha (one value per study = mean across samples):
    1.  q0D — Hill q=0  (Species Richness)
    2.  q1D — Hill q=1  (Shannon Effective Diversity)
    3.  q2D — Hill q=2  (Simpson Effective Diversity)

    Beta (one value per study):
    4.  Jost_beta   — Multiplicative beta (gamma / mean_alpha), Hill q=1
    5.  Whittaker_b — Whittaker multiplicative beta (S_T / mean_Si)
    6.  bSOR        — Baselga multi-site Sørensen dissimilarity
    7.  bSIM        — Baselga turnover component (bNES = bSOR - bSIM)

    References
    ----------
    Hill (1973) Ecology 54:427-432
    Jost (2007) Ecology 88:2427-2439
    Whittaker (1960) Ecol. Monogr. 30:279-338
    Baselga (2010) Global Ecol. Biogeogr. 19:134-143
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
        #H = -np.sum(p * np.log(p))
        H = -np.sum(p * np.log(p + 1e-12))
        return math.exp(H)


    def hill_q2(self, p: np.ndarray) -> float:
        """
        Simpson effective diversity: 1 / sum(p^2).  Returns 0 if all p=0.
        So sum(p^2) is large when one taxon dominates, and small when abundances are spread evenly. Taking the reciprocal flips this: high dominance → low diversity.
        The output number tells how many taxa's dominate.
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
        pooled = df.sum(axis=1)          # sum counts/abundances across samples
        p = self.to_relative(pooled)
        return {
            "gamma_q0": self.hill_q0(p),
            "gamma_q1": self.hill_q1(p),
            "gamma_q2": self.hill_q2(p),
        }


    # ── Beta diversity (study-level) ──────────────────────────────────────────────

    def jost_beta(self, df: pd.DataFrame, q: int = 1) -> float:
        """
        Jost (2007) multiplicative beta: gamma / mean_alpha.
        Computed for the requested Hill order q (default q=1).
        Interpretation: effective number of distinct communities within the study.
        """
        alpha_fn = {0: self.hill_q0, 1: self.hill_q1, 2: self.hill_q2}[q]
        gamma_fn  = {0: self.hill_q0, 1: self.hill_q1, 2: self.hill_q2}[q]

        alphas = [alpha_fn(self.to_relative(df[c])) for c in df.columns]
        mean_alpha = np.mean(alphas)

        pooled = df.sum(axis=1)
        gamma  = gamma_fn(self.to_relative(pooled))

        if mean_alpha == 0:
            return float("nan")
        return gamma / mean_alpha


    def whittaker_beta(self, df: pd.DataFrame) -> float:
        """
        Whittaker (1960) multiplicative beta: S_T / mean(S_i).
        Presence/absence version (q=0).
        """
        # per-sample richness
        si = [(df[c] > 0).sum() for c in df.columns]
        mean_si = np.mean(si)
        s_total = (df.sum(axis=1) > 0).sum()   # gamma richness
        if mean_si == 0:
            return float("nan")
        return s_total / mean_si


    def baselga_multisite(self, df: pd.DataFrame) -> dict:
        """
        Baselga (2010) multi-site beta partitioning.

        Uses presence/absence across samples (sites).

        bSOR = (sum_Si - S_T) / sum_Si          [total dissimilarity, 0-1]
        bSIM = (sum_Si - S_T) / (sum_Si - S_T + A)  [turnover component]
        bNES = bSOR - bSIM                       [nestedness component]

        where A = minimum number of species shared in any pairwise comparison.

        Reference: Baselga (2010) Global Ecol. Biogeogr. 19:134-143, eqs 7-9.
        """
        # Binary presence/absence matrix: taxa × samples
        pa = (df > 0).astype(int)
        samples = pa.columns.tolist()
        n = len(samples)

        # Per-sample richness
        S_i = [pa[c].sum() for c in samples]
        sum_Si = sum(S_i)

        # Gamma richness
        S_T = (pa.sum(axis=1) > 0).sum()

        if sum_Si == 0:
            return {"bSOR": float("nan"), "bSIM": float("nan"), "bNES": float("nan")}

        numerator = sum_Si - S_T   # shared species "excess"

        bSOR = numerator / sum_Si

        # --- pairwise turnover components ---
        sum_min_bc = 0
        sum_min_bc_plus_a = 0

        for i, j in itertools.combinations(samples, 2):
            si = pa[i]
            sj = pa[j]

            a = np.sum((si == 1) & (sj == 1))  # shared
            b = np.sum((si == 1) & (sj == 0))  # unique to i
            c = np.sum((si == 0) & (sj == 1))  # unique to j

            min_bc = min(b, c)

            sum_min_bc += min_bc
            sum_min_bc_plus_a += (min_bc + a)

        bSIM = sum_min_bc / sum_min_bc_plus_a if sum_min_bc_plus_a > 0 else np.nan
        bNES = bSOR - bSIM if not np.isnan(bSIM) else np.nan

        return {"bSOR": round(bSOR, 6), "bSIM": round(bSIM, 6), "bNES": round(bNES, 6)}