"""Hierarchical statistics (report 11.3): problem = sampling unit, seeds nested inside problems."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def to_frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if "correct" in df:
        df["correct"] = df["correct"].astype(float)
    for c in ("loop", "non_terminated"):
        if c in df:
            df[c] = df[c].astype(float)
    return df


def per_problem(df: pd.DataFrame, metric: str, key: str = "tag") -> pd.DataFrame:
    """Mean of `metric` over all seeds of each (problem, method-cell): rows problems, cols cells."""
    return df.groupby(["problem_id", key])[metric].mean().unstack(key)


def _matrix(df, metric, key, cell):
    sub = df[df[key] == cell]
    groups = sub.groupby("problem_id")[metric].apply(list)
    return groups


def paired_bootstrap(df: pd.DataFrame, metric: str, a: str, b: str, key: str = "tag",
                     n_boot: int = 5000, seed: int = 0, two_stage: bool = False, ci: float = 0.95) -> Dict:
    """Cluster bootstrap of mean_problem( mean_seeds(a) - mean_seeds(b) ).

    Problems resampled with replacement, each bringing all its seeds. two_stage=True
    also resamples seeds within each drawn problem (separately per method).
    """
    ga, gb = _matrix(df, metric, key, a), _matrix(df, metric, key, b)
    pids = sorted(set(ga.index) & set(gb.index))
    if not pids:
        raise ValueError("no shared problems")
    rng = np.random.default_rng(seed)

    def pad(groups):
        S = max(len(groups[p]) for p in pids)
        M = np.full((len(pids), S), np.nan)
        cnt = np.zeros(len(pids), dtype=int)
        for i, p in enumerate(pids):
            v = groups[p]
            M[i, :len(v)] = v
            cnt[i] = len(v)
        return M, cnt

    # Ma/Mb: [problems, seeds] matrices (NaN-padded, since methods may have different seed counts).
    Ma, ca = pad(ga)
    Mb, cb = pad(gb)
    # Per-problem difference of seed-averaged scores; the point estimate is their mean.
    da = np.nanmean(Ma, 1) - np.nanmean(Mb, 1)
    point = float(da.mean())
    n = len(pids)
    # Resample PROBLEMS with replacement (seeds of one problem are correlated, so the
    # problem is the independent unit). Each row of idx is one bootstrap replicate.
    idx = rng.integers(0, n, size=(n_boot, n))
    if not two_stage:
        boots = da[idx].mean(1)
    else:
        def resample(M, cnt):
            Sm = M.shape[1]
            c = cnt[idx]                                                   # [n_boot, n]
            draws = (rng.random((n_boot, n, Sm)) * c[..., None]).astype(int)
            vals = M[idx[..., None], draws]                                # [n_boot, n, Sm]
            mask = np.arange(Sm)[None, None, :] < c[..., None]
            return np.where(mask, vals, 0).sum(-1) / c
        boots = (resample(Ma, ca) - resample(Mb, cb)).mean(1)
    # Percentile CI; if it excludes 0 the difference is reported as significant.
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    pa, pb = np.nanmean(Ma, 1), np.nanmean(Mb, 1)
    return dict(a=a, b=b, metric=metric, n_problems=n, diff=point, lo=float(lo), hi=float(hi),
                two_stage=two_stage, wins=int((pa > pb).sum()), ties=int((pa == pb).sum()),
                losses=int((pa < pb).sum()),
                within_problem_sd_a=float(np.nanmean(np.nanstd(Ma, 1))),
                within_problem_sd_b=float(np.nanmean(np.nanstd(Mb, 1))))


def cell_summary(df: pd.DataFrame, key: str = "tag", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per cell: accuracy with problem-cluster bootstrap CI, loop rate, length, memory."""
    rng = np.random.default_rng(seed)
    out = []
    for cell, sub in df.groupby(key):
        pp = sub.groupby("problem_id")["correct"].mean().values      # accuracy per problem (over seeds)
        bs = pp[rng.integers(0, len(pp), size=(n_boot, len(pp)))].mean(1)  # problem-level bootstrap
        out.append(dict(cell=cell, method=sub["method"].iloc[0], B_gen=sub["B_gen"].iloc[0],
                        n_problems=len(pp), n_runs=len(sub), acc=pp.mean(),
                        acc_lo=np.quantile(bs, 0.025), acc_hi=np.quantile(bs, 0.975),
                        loop_rate=sub["loop"].mean(), nonterm_rate=sub["non_terminated"].mean(),
                        mean_gen_tokens=sub["gen_tokens"].mean(),
                        mean_peak_kv_MB=sub["peak_kv_bytes"].mean() / 2**20,
                        mean_flush_s=sub["flush_time_s"].mean()))
    return pd.DataFrame(out).sort_values(["method", "B_gen"])


def length_inflation(df: pd.DataFrame, ref_tag: str, key: str = "tag") -> pd.DataFrame:
    pp = per_problem(df, "gen_tokens", key)
    return (pp.div(pp[ref_tag], axis=0)).mean().rename("length_ratio_vs_ref").to_frame()


def seed_variance_report(df: pd.DataFrame, key: str = "tag") -> pd.DataFrame:
    """Within-problem SD across seeds (sets the final seed count, report 11.3 step 6)."""
    g = df.groupby([key, "problem_id"])["correct"]
    return g.std(ddof=1).groupby(level=0).mean().rename("mean_within_problem_sd").to_frame()
