"""Statistical significance tests, effect sizes, and per-query drift analysis.

Spec:
- Paired t-test and Wilcoxon signed-rank test on per-query scores (p < 0.05),
  with effect sizes (Cohen's d_z for paired t-test, matched-pairs rank-biserial
  correlation r for Wilcoxon).
- Per-query wins and losses against BM25 to examine query drift.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from scipy import stats


def paired_significance(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compare two aligned per-query score arrays (A vs B, diff = A - B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    diff = a - b
    n = int(len(diff))
    mean_a = float(np.mean(a)) if n > 0 else 0.0
    mean_b = float(np.mean(b)) if n > 0 else 0.0
    mean_diff = float(np.mean(diff)) if n > 0 else 0.0
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    # Paired t-test & Cohen's d_z
    if n > 1 and std_diff > 0.0:
        t_res = stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        t_pval = float(t_res.pvalue)
        cohens_dz = mean_diff / std_diff
    else:
        t_stat = 0.0
        t_pval = 1.0
        cohens_dz = 0.0

    # Wilcoxon signed-rank test & matched-pairs rank-biserial correlation r
    nonzero_mask = np.abs(diff) > 1e-12
    nz_diff = diff[nonzero_mask]
    n_nz = int(len(nz_diff))
    if n_nz > 0:
        w_res = stats.wilcoxon(nz_diff, zero_method="wilcox", alternative="two-sided")
        w_stat = float(w_res.statistic)
        w_pval = float(w_res.pvalue)
        ranks = stats.rankdata(np.abs(nz_diff))
        w_plus = float(np.sum(ranks[nz_diff > 0]))
        w_minus = float(np.sum(ranks[nz_diff < 0]))
        rank_sum = w_plus + w_minus
        # Matched-pairs rank-biserial correlation r in [-1, 1]
        rank_biserial_r = (w_plus - w_minus) / rank_sum if rank_sum > 0 else 0.0
    else:
        w_stat = 0.0
        w_pval = 1.0
        rank_biserial_r = 0.0

    wins_mask = diff > 1e-12
    losses_mask = diff < -1e-12
    wins = int(np.sum(wins_mask))
    losses = int(np.sum(losses_mask))
    ties = n - wins - losses

    return {
        "n_queries": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "t_stat": t_stat,
        "t_pvalue": t_pval,
        "t_significant": bool(t_pval < alpha),
        "cohens_dz": float(cohens_dz),
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_pval,
        "wilcoxon_significant": bool(w_pval < alpha),
        "rank_biserial_r": float(rank_biserial_r),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_gain_on_wins": float(np.mean(diff[wins_mask])) if wins > 0 else 0.0,
        "mean_loss_on_losses": float(np.mean(diff[losses_mask])) if losses > 0 else 0.0,
        "max_win": float(np.max(diff[wins_mask])) if wins > 0 else 0.0,
        "max_loss": float(np.min(diff[losses_mask])) if losses > 0 else 0.0,
    }
