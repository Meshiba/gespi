import os
import math
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from numpy.random import SeedSequence
from tqdm.auto import tqdm
import matplotlib.pyplot as plt


import numpy as np
import math
from itertools import combinations
from typing import Tuple

import numpy as np
from typing import Tuple, Optional
from typing import Tuple
import numpy as np

from math import comb
import itertools


from itertools import combinations
from math import comb
from typing import Tuple
import numpy as np


def prem_test_one_sided(
    x: np.ndarray,
    y: np.ndarray,
    alternative: str = "greater",
    limit_permutations: int = 10_000,  # number of Monte Carlo shuffles
) -> Tuple[float, float, float]:
    """
    Monte Carlo one-sided permutation test for two independent samples.

    - Test statistic: T = mean(x) - mean(y)
    - Null hypothesis H0: labels don't matter (no effect)
    - Alternative:
        "greater": H1: mean(x) > mean(y)  -> p = P(T_perm >= T_obs)
        "less":    H1: mean(x) < mean(y)  -> p = P(T_perm <= T_obs)

    Returns (nan, nan, p_value) for backward compatibility with your original signature.
    """

    # --- 1) Clean inputs: coerce to 1D arrays and drop non-finite values ---
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if x.size == 0 or y.size == 0:
        raise ValueError("Both samples must contain at least one finite value.")

    alt = alternative.lower()
    if alt not in {"greater", "less"}:
        raise ValueError('alternative must be "greater" or "less"')

    # (2) Observed statistic
    norm_by_std = True
    if norm_by_std:
        s1, s2 = x.std(), y.std()
        n1, n2 = x.size, y.size
        se2 = s1**2 / n1 + s2**2 / n2
        T_obs = float(x.mean() - y.mean()) / math.sqrt(se2)
    else:
        T_obs = float(x.mean() - y.mean())
        

    # (3) Build the null by shuffling labels (Monte Carlo only)
    # Pool all values; a shuffle corresponds to reassigning labels under H0.
    z = np.concatenate([x, y]).astype(float, copy=False)
    n1 = x.size
    n = z.size
    rng = np.random.default_rng()  # simple, no need for extra options

    tail_count = 0  # how many permuted stats are at least as extreme as T_obs
    eq_count = 1  # how many permuted stats are equal to T_obs
    for _ in range(int(limit_permutations)):
        # Shuffle all values, then split the first n1 as "x", the rest as "y"
        permuted = rng.permutation(n)
        x_perm = z[permuted[:n1]]
        y_perm = z[permuted[n1:]]

        # Permutation statistic for this shuffle
        if norm_by_std:
            s1, s2 = x_perm.std(), y_perm.std()
            n1, n2 = x_perm.size, y_perm.size
            se2 = s1**2 / n1 + s2**2 / n2
            T_perm = float(x_perm.mean() - y_perm.mean()) / math.sqrt(se2)
        else:
            T_perm = float(x_perm.mean() - y_perm.mean())

        # One-sided tail count (include ties: "at least as extreme")
        if (alt == "greater" and T_perm > T_obs) or (alt == "less" and T_perm < T_obs):
            tail_count += 1
        eq_count += 1 if T_perm == T_obs else 0

    # (4) Monte Carlo p-value: proportion of extreme permutations
    U = np.random.uniform(0, 1)
    p_value = (tail_count + eq_count*U) / (float(limit_permutations)+1)

    return (float("nan"), float("nan"), float(p_value))




def plot_pos_neg_histograms(pos_vals, neg_vals, bins=50, density=False, title='Distribution of Mean Heatmap Values', ax=None):
    """
    Plot overlapping histograms for positive (green) and negative (orange) values.

    Parameters
    ----------
    pos_vals : array-like
        Positive-group values. Can be (N,), (N,1), etc.
    neg_vals : array-like
        Negative-group values. Can be (M,), (M,1), etc.
    bins : int
        Number of histogram bins (shared for both).
    density : bool
        If True, plot probability densities instead of counts.
    title : str
        Plot title.
    ax : matplotlib.axes.Axes or None
        Optional existing axes to draw on. If None, a new figure/axes is created.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plotted histograms.
    """
    pos_vals = np.asarray(pos_vals).ravel()
    neg_vals = np.asarray(neg_vals).ravel()

    # Drop NaN/inf just in case
    pos_vals = pos_vals[np.isfinite(pos_vals)]
    neg_vals = neg_vals[np.isfinite(neg_vals)]

    # Shared bins for comparability
    lo = min(pos_vals.min(), neg_vals.min())
    hi = max(pos_vals.max(), neg_vals.max())
    bins_arr = np.linspace(lo, hi, bins)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(pos_vals, bins=bins_arr, alpha=0.7, color='green', label='Positive', density=density)
    ax.hist(neg_vals, bins=bins_arr, alpha=0.7, color='orange', label='Negative', density=density)

    ax.set_xlabel('Mean heatmap value')
    ax.set_ylabel('Density' if density else 'Count')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return ax

def plot4paper(save_path, results, x='Class', y='Coverage', hue='Method',
               methods2plot=None, fig_type='bxp', font_size=26,
               horizontal_line=None):
    """
    Generates and saves a publication-quality boxplot, violin plot, or lineplot.

    Parameters:
    - save_path: directory to save the PDF plots
    - results: DataFrame containing experiment results
    - x: column name for x-axis
    - y: column name for y-axis
    - hue: grouping column for color and legend
    - methods2plot: list of methods to include
    - fig_type: 'bxp' (boxplot), 'violin', or 'line'
    - font_size: font size for axis and legend
    - horizontal_line: dict with keys 'value' and 'legend' to plot a horizontal reference line
    """
    import seaborn as sns
    import matplotlib.pyplot as plt
    import os

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams['font.size'] = font_size

    if methods2plot is None:
        methods2plot = sorted(results[hue].unique())

    results = results.copy()
    results = results[results[hue].isin(methods2plot)].dropna(subset=[x, y, hue])

    if results.empty:
        print("No data to plot after filtering. Skipping.")
        return

    # Plot setup
    plt.figure(figsize=(8, 5))
    sns.set_context("notebook", font_scale=1.3)

    # Plot type
    if fig_type == 'bxp':
        ax = sns.boxplot(data=results, x=x, y=y, hue=hue, showmeans=False)
    elif fig_type == 'violin':
        ax = sns.violinplot(data=results, x=x, y=y, hue=hue, inner='quartile')
    elif fig_type == 'line':
        ax = sns.lineplot(data=results, x=x, y=y, hue=hue, marker='o')
    else:
        raise ValueError("fig_type must be 'bxp', 'violin', or 'line'")

    ax.set_xlabel(x, fontsize=font_size)
    ax.set_ylabel(y, fontsize=font_size)
    ax.tick_params(axis='both', which='major', labelsize=font_size)

    if fig_type != 'line':
        plt.xticks(rotation=45, ha='right')

    # Add horizontal line if provided
    if horizontal_line is not None:
        y_val = horizontal_line.get("value", 0.0)
        ax.axhline(y=y_val, color='black', linestyle='--', linewidth=1)

    file_safe_y = y.lower().replace(" ", "_")
    os.makedirs(f"{save_path}/", exist_ok=True)
    plt.tight_layout()
    plt.legend(title=hue, loc='center left', bbox_to_anchor=(1.04, 0.5))

    plt.savefig(f"{save_path}/{file_safe_y}_{fig_type}.pdf", bbox_inches="tight")

    # Save version without legend
    ax.get_legend().remove()
    plt.savefig(f"{save_path}/{file_safe_y}_{fig_type}_no_legend.pdf", bbox_inches="tight")
    plt.close()
    print(f"Successfully saved plot to:\n{save_path}/{file_safe_y}_{fig_type}.pdf")











def load_heatmaps(base_dir, class_ids, mmap=False):
    heatmaps_list = []
    for class_id in class_ids:
        try:
            class_heatmap_path = os.path.join(base_dir, f"{class_id:04d}", "heatmaps.npy")
            arr = np.load(class_heatmap_path, mmap_mode='r' if mmap else None)
        except Exception as e:
            print(f"Error loading heatmaps for class {class_id}: {e}")
            continue
        heatmaps_list.append(arr)
    # Concatenate examples along the first dimension
    heatmaps = np.concatenate(heatmaps_list, axis=0)
    return heatmaps

def _pvalue_from_t(t_stat, df, alternative="greater"):
    """
    Return a p-value for a t statistic with given df. 
    """
    try:
        from scipy.stats import t as student_t
        if alternative == "greater":
            return student_t.sf(t_stat, df)
        elif alternative == "less":
            return student_t.cdf(t_stat, df)
        elif alternative == "two-sided":
            return 2.0 * student_t.sf(abs(t_stat), df)
        else:
            raise ValueError("alternative must be 'greater', 'less', or 'two-sided'")
    except Exception:
        # Normal approximation if SciPy not available
        warnings.warn("SciPy not found; using normal approximation for p-value.")
        z = t_stat
        if alternative == "greater":
            return 0.5 * math.erfc(z / math.sqrt(2))
        elif alternative == "less":
            return 0.5 * math.erfc(-z / math.sqrt(2))
        else:  # two-sided
            return math.erfc(abs(z) / math.sqrt(2))

def test_one_sided(x, y, alternative="greater",use_scipy=False, method="perm"):
    if method == "welch":
        return welch_t_test_one_sided(x, y, alternative=alternative,use_scipy=use_scipy)
    elif method == "perm":
        return prem_test_one_sided(x, y, alternative=alternative)
    else:
        raise ValueError(f"Invalid method: {method}")



def welch_t_test_one_sided(x, y, alternative="greater",use_scipy=False):
    """
    Welch's t-test (does not assume equal variances).
    Tests mean(x) ? mean(y), where ? corresponds to `alternative`.
    Returns: (t_stat, df, p_value)
    """
    if use_scipy:
        from scipy.stats import ttest_ind
        t_stat, p = ttest_ind(x, y, alternative=alternative, equal_var=False)
        df = None    
    else:
        x = np.asarray(x)
        y = np.asarray(y)
        nx, ny = x.size, y.size
        mx, my = x.mean(), y.mean()
        vx, vy = x.var(ddof=1), y.var(ddof=1)

        se2 = vx / nx + vy / ny
        t_stat = (mx - my) / math.sqrt(se2)

        # Welch–Satterthwaite df
        num = se2**2
        den = (vx**2) / (nx**2 * (nx - 1)) + (vy**2) / (ny**2 * (ny - 1))
        df = num / den

        p = _pvalue_from_t(t_stat, df, alternative=alternative)
    return t_stat, df, p

def exp_instance(
    real_data_a,
    real_data_b,
    synth_data_a,
    synth_data_b,
    n_real,
    n_synth,
    seed,
    alpha,
    epsilon,
    alternative,
    replace,
    debug,
    return_full,
    method,
):
    """
    Draw subsamples from real_data_a/real_data_b and run a one-sided t-test.
    Returns p-value by default; if return_full=True returns a dict with details.
    """
    rng = np.random.default_rng(seed)

    if method == "OnlyReal":
        a = rng.choice(np.asarray(real_data_a).ravel(), size=n_real, replace=replace)
        b = rng.choice(np.asarray(real_data_b).ravel(), size=n_real, replace=replace)
        t_stat, df, p = test_one_sided(a, b, alternative=alternative)
        reject = p <= alpha
        
    elif method == "OnlySynth":
        # synth data 
        a_synth = rng.choice(np.asarray(synth_data_a).ravel(), size=n_synth, replace=replace)
        b_synth = rng.choice(np.asarray(synth_data_b).ravel(), size=n_synth, replace=replace)
        _, _, p_both = test_one_sided(a_synth, b_synth, alternative=alternative)
        p = p_both
        reject = p <= alpha

    elif method == "GESPI":
        
        # real data
        a_real = rng.choice(np.asarray(real_data_a).ravel(), size=n_real, replace=replace)
        b_real = rng.choice(np.asarray(real_data_b).ravel(), size=n_real, replace=replace)
        _, _, p_real = test_one_sided(a_real, b_real, alternative=alternative)
        
        # synth data 
        a_synth = rng.choice(np.asarray(synth_data_a).ravel(), size=n_synth, replace=replace)
        b_synth = rng.choice(np.asarray(synth_data_b).ravel(), size=n_synth, replace=replace)
        _, _, p_synth = test_one_sided(a_synth, b_synth, alternative=alternative)
    
        # combined data
        a_both = np.concatenate([a_real, a_synth], axis=0)
        b_both = np.concatenate([b_real, b_synth], axis=0)
        _, _, p_both = test_one_sided(a_both, b_both, alternative=alternative)
        reject = (p_real <= (alpha + epsilon)) and (p_both <= alpha) or (p_real <= alpha)
        p = -1

    else:
        raise ValueError(f"Invalid method: {method}")

    if debug:
        tail = {"greater": ">", "less": "<", "two-sided": "!="}[alternative]
        print(f"H0: mu_A { '<=' if alternative=='greater' else '>=' if alternative=='less' else '==' } mu_B   "
              f"vs   H1: mu_A {tail} mu_B")
        print(f"t = {t_stat:.4f}, df = {df:.2f}, p = {p:.10f}")
        print(f"Reject H0 at alpha={alpha}?  {'YES' if reject else 'NO'}")

    if return_full:
        return {
            "p": float(p),
            "reject": bool(reject),
            "t": float(t_stat),
            "df": float(df),
            "mean_real": float(a.mean()),
            "mean_synth": float(b.mean()),
            "sd_A": float(a.std(ddof=1)),
            "sd_B": float(b.std(ddof=1)),
            "seed": int(seed),
            "n_real": int(n_real),
            "n_synth": int(n_synth),
            "alpha": float(alpha),
            "alternative": str(alternative),
            "method": method,
        }
    return reject, float(p)


# --- worker for multiprocessing (must be top-level / picklable) ---
def _exp_worker(args):
    (real_data_a, real_data_b, synth_data_a, synth_data_b, n_real, n_synth, seed, alpha, epsilon, alternative, replace, method) = args
    reject, p = exp_instance(
        real_data_a, 
        real_data_b,
        synth_data_a,
        synth_data_b,
        n_real=n_real, 
        n_synth=n_synth,
        seed=seed, 
        alpha=alpha,
        epsilon=epsilon,
        alternative=alternative,
        replace=replace,
        debug=False,
        return_full=False,
        method=method,
    )
    return (reject, p)


def run_exp(
    real_data_a,
    real_data_b,
    synth_data_a, 
    synth_data_b,
    n_real,
    n_synth,
    n_times,
    alpha,
    epsilon,
    alternative,
    replace,
    base_seed,
    n_jobs,
    return_details,
    method,
):
    """
    Run the experiment n_times with different seeds (multiprocessing) and return power.

    Power is estimated as the proportion of rejections of H0 at the given alpha.

    Parameters
    ----------
    real_data_a, real_data_b : array-like
        Populations to sample from.
    n_real, n_synth : int
        Sample sizes per replicate for A and B.
    n_times : int
        Number of replicates (Monte Carlo runs).
    alpha : float
        Significance level.
    alternative : {'greater','less','two-sided'}
        Direction of the test.
    equal_var : bool
        If True, use pooled (equal-variance) t-test; else Welch.
    replace : bool
        If True, sample with replacement.
    base_seed : int or None
        Seed for reproducible independent child seeds (via SeedSequence).
        If None, seeds are generated from system entropy.
    n_jobs : int or None
        Number of worker processes. Defaults to os.cpu_count().

    Returns
    -------
    power : float
        Estimated power (mean rejection rate).
    If return_details=True, also returns a dict with extra info.
    """
    if n_times <= 0:
        raise ValueError("n_times must be positive.")

    n_jobs = n_jobs or os.cpu_count() or 1

    # Spawn independent child seeds
    ss = SeedSequence(base_seed) if base_seed is not None else SeedSequence()
    child_ss = ss.spawn(n_times)
    # Convert each to a plain Python int seed
    seeds = [int(s.generate_state(1, dtype=np.uint32)[0]) for s in child_ss]

    # Prepare args for each replicate
    packed = [
        (np.asarray(real_data_a), np.asarray(real_data_b), np.asarray(synth_data_a), np.asarray(synth_data_b), n_real, n_synth, seed, alpha, epsilon, alternative, replace, method)
        for seed in seeds
    ]

    # Run in parallel
    rejects = []
    pvals = []
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        for rej, p in ex.map(_exp_worker, packed, chunksize=max(1, n_times // (10 * n_jobs))):
            rejects.append(rej)
            pvals.append(p)

    rejects = np.asarray(rejects, dtype=bool)
    pvals = np.asarray(pvals, dtype=float)
    power = float(rejects.mean())

    if not return_details:
        return power

    # n = rejects.size
    
    return {
        "power": power,
        "alpha": float(alpha),
        "epsilon": float(epsilon),
        "n_real": int(n_real),
        "n_synth": int(n_synth),
        "n_jobs": int(n_jobs),
        "alternative": str(alternative),
        "replace": bool(replace),
        "base_seed": None if base_seed is None else int(base_seed),
        "p_values": pvals,           # you can drop this if you prefer less memory use
        "method": method,
        "seeds": seeds               # for reproducibility / reruns
    }


from itertools import product
from tqdm import tqdm
import pandas as pd

def run_multiple_experiments(
    real_data_a, 
    real_data_b,
    synth_data_a, 
    synth_data_b,
    n_experiments, 
    n_real, 
    n_synth, 
    n_times,
    alpha, 
    epsilon,
    alternative, 
    replace, 
    base_seed,
    n_jobs, 
    return_details, 
    method
):
    n_times_val = n_times[0] if isinstance(n_times, (list, tuple)) else n_times
    total = len(method) * len(n_real) * len(n_synth) * len(alpha) * len(epsilon) * n_experiments

    results = []
    for method_, n_real_, n_synth_, alpha_, epsilon_, seed in tqdm(
        product(method, n_real, n_synth, alpha, epsilon, range(n_experiments)),
        total=total,
        desc="Running experiments"
    ):
        # Optional: show current combo
        # tqdm.write(f"method={method_}, n_real={n_real_}, n_synth={n_synth_}, alpha={alpha_}, seed={seed}")

        res = run_exp(
            real_data_a,
            real_data_b,
            synth_data_a,
            synth_data_b,
            n_real=n_real_,
            n_synth=n_synth_,
            n_times=n_times_val,
            alpha=alpha_,
            epsilon=epsilon_,
            alternative=alternative,
            replace=replace,
            base_seed=base_seed + seed,
            n_jobs=n_jobs,
            return_details=return_details,
            method=method_,            
        )
        results.append(res)
    return pd.DataFrame(results)


# --- run each replicate serially (no inner pool) ---
def run_exp(
    real_data_a,
    real_data_b,
    synth_data_a, 
    synth_data_b,
    n_real,
    n_synth,
    n_times,
    alpha,
    epsilon,
    alternative,
    replace,
    base_seed,
    n_jobs,              # kept in signature; ignored here (outer loop parallelizes)
    return_details,
    method,
):
    """
    Run the experiment n_times with different seeds (now serial inside; parallelized outside).
    """
    if n_times <= 0:
        raise ValueError("n_times must be positive.")

    # Spawn independent child seeds
    ss = SeedSequence(base_seed) if base_seed is not None else SeedSequence()
    child_ss = ss.spawn(n_times)
    seeds = [int(s.generate_state(1, dtype=np.uint32)[0]) for s in child_ss]

    # Prepare args for each replicate
    packed = [
        (np.asarray(real_data_a), np.asarray(real_data_b), 
         np.asarray(synth_data_a), np.asarray(synth_data_b),
         n_real, n_synth, seed, alpha, epsilon, alternative, replace, method)
        for seed in seeds
    ]

    # Run serially over seeds
    rej_list = []
    pval_list = []
    for args in packed:
        rej, p = _exp_worker(args)     # reuse existing worker
        rej_list.append(rej)
        pval_list.append(p)

    rejects = np.asarray(rej_list, dtype=bool)
    pvals = np.asarray(pval_list, dtype=float)
    power = float(rejects.mean())


    if not return_details:
        return power

    return {
        "power": power,
        "alpha": float(alpha),
        "epsilon": float(epsilon),
        "n_real": int(n_real),
        "n_synth": int(n_synth),
        "n_jobs": 1,  # inner loop is serial now
        "alternative": str(alternative),
        "replace": bool(replace),
        "base_seed": None if base_seed is None else int(base_seed),
        "p_values": pvals,
        "method": method,
        "seeds": seeds,
    }


# --- worker for the BIG outer loop (one full combo) ---
def _combo_worker(args):
    (
        real_data_a, real_data_b,
        synth_data_a, synth_data_b,
        n_real_, n_synth_, n_times_val,
        alpha_, epsilon_,
        alternative, replace,
        base_seed, seed_offset,
        return_details, method_
    ) = args

    # important: avoid nested pools -> n_jobs=1 here
    return run_exp(
        real_data_a=real_data_a,
        real_data_b=real_data_b,
        synth_data_a=synth_data_a,
        synth_data_b=synth_data_b,
        n_real=n_real_,
        n_synth=n_synth_,
        n_times=n_times_val,
        alpha=alpha_,
        epsilon=epsilon_,
        alternative=alternative,
        replace=replace,
        base_seed=(None if base_seed is None else base_seed + seed_offset),
        n_jobs=1,
        return_details=return_details,
        method=method_,
    )


# --- parallelize across the large product of experiment combos ---
def run_multiple_experiments(
    real_data_a, 
    real_data_b,
    synth_data_a, 
    synth_data_b,
    n_experiments, 
    n_real, 
    n_synth, 
    n_times,
    alpha, 
    epsilon,
    alternative, 
    replace, 
    base_seed,
    n_jobs,             # now used for OUTER parallelism
    return_details, 
    method
):
    n_times_val = n_times[0] if isinstance(n_times, (list, tuple)) else n_times
    total = len(method) * len(n_real) * len(n_synth) * len(alpha) * len(epsilon) * n_experiments

    # pack every combo so each task is "big"
    packed = [
        (real_data_a, real_data_b,
         synth_data_a, synth_data_b,
         n_real_, n_synth_, n_times_val,
         alpha_, epsilon_,
         alternative, replace,
         base_seed, seed_offset,
         return_details, method_)
        for method_ in method
        for n_real_ in n_real
        for n_synth_ in n_synth
        for alpha_ in alpha
        for epsilon_ in epsilon
        for seed_offset in range(n_experiments)
    ]

    results = []
    max_workers = n_jobs or os.cpu_count() or 1
    chunksize = max(1, total // (10 * max_workers))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for res in tqdm(ex.map(_combo_worker, packed, chunksize=chunksize),
                        total=total, desc="Running experiments"):
            results.append(res)

    return pd.DataFrame(results)

def get_latest_version(save_path):
    return max(int(x.split("v")[1]) for x in os.listdir(save_path) if x.startswith("v"))

base_save_path = "./results/"
save_path = f"{base_save_path}/v{get_latest_version(base_save_path)+1}"
# print(f"results will be saved to: \n>>> {save_path}")
if not os.path.exists(save_path):
    os.makedirs(save_path, exist_ok=True)

neg_class_id1 = [
    993,
    991,
    444
  ]

neg_class_id2 = [
    852,
    994,
    626,
  ]

def print_exp_params(exp_params):
    print("-"*100)
    print("Experiment parameters:")
    print(f"n_experiments: {exp_params.get('n_experiments')}")
    print(f"n_times: {exp_params.get('n_times')}")
    print(f"n_real: {exp_params.get('n_real')}")
    print(f"n_synth: {exp_params.get('n_synth')}")
    print(f"alpha: {exp_params.get('alpha')}")
    print(f"epsilon: {exp_params.get('epsilon')}")
    print(f"alternative: {exp_params.get('alternative')}")
    print(f"replace: {exp_params.get('replace')}")
    print(f"base_seed: {exp_params.get('base_seed')}")
    print(f"n_jobs: {exp_params.get('n_jobs')}")
    print(f"return_details: {exp_params.get('return_details')}")
    print(f"method: {exp_params.get('method')}")
    print(f"pos_class_id: {exp_params.get('pos_class_id')}")
    print(f"neg_class_id: {exp_params.get('neg_class_id')}")
    print(f"neg_class_id1: {exp_params.get('neg_class_id1')}")
    print(f"neg_class_id2: {exp_params.get('neg_class_id2')}")
print(f"available cpus: {os.cpu_count()}")


exp_params = {
                "n_experiments":1000,
                "n_times": [100],
                "n_real": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                "n_synth": [100],
                "alpha": [0.1],
                "epsilon": [0.05],
                "alternative": "greater",
                "replace": True,
                "base_seed": 26,
                "n_jobs": None,
                "return_details": True,
                "method": ["OnlyReal", "OnlySynth", "GESPI"],
                "pos_class_id": pos_class_id,
                "neg_class_id": neg_class_id,
                "neg_class_id1": neg_class_id1,
                "neg_class_id2": neg_class_id2,
}

run_power = False
if run_power:
    print_exp_params(exp_params)

import os, json
with open(os.path.join(save_path, "exp_params1.json"), "w", encoding="utf-8") as f:
    json.dump(exp_params, f, indent=2, sort_keys=True, ensure_ascii=False)
    f.write("\n")  # optional: newline at EOF

exp_params.pop("pos_class_id")
exp_params.pop("neg_class_id")
exp_params.pop("neg_class_id1")
exp_params.pop("neg_class_id2")

base_dir = "./CLIP-DC/imagenet/L22.H6"
pos_heatmaps = load_heatmaps(base_dir, class_ids=pos_class_id)
neg_heatmaps = load_heatmaps(base_dir, class_ids=neg_class_id)
abs_pos_heatmaps = np.abs(pos_heatmaps)*1000
abs_neg_heatmaps = np.abs(neg_heatmaps)*1000
real_data_a = abs_pos_heatmaps.mean(axis=(2, 3)).flatten()
real_data_b = abs_neg_heatmaps.mean(axis=(2, 3)).flatten()

# synth data
base_dir = "./CLIP-DC/flux/L22.H6"
pos_heatmaps = load_heatmaps(base_dir, class_ids=pos_class_id)
neg_heatmaps = load_heatmaps(base_dir, class_ids=neg_class_id)
abs_pos_heatmaps = np.abs(pos_heatmaps)*1000
abs_neg_heatmaps = np.abs(neg_heatmaps)*1000
synth_data_a = abs_pos_heatmaps.mean(axis=(2, 3)).flatten()
synth_data_b = abs_neg_heatmaps.mean(axis=(2, 3)).flatten()

# run experiments
results_df = run_multiple_experiments(real_data_a, real_data_b, synth_data_a, synth_data_b, **exp_params)

if not os.path.exists(save_path):
    os.makedirs(save_path, exist_ok=True)
results_df.to_parquet(os.path.join(save_path, "results_power.parquet"))
print(f"Results saved to: \n>>> {save_path}")
methods2plot = ["OnlyReal", "OnlySynth", "GESPI"]
results_df = results_df.rename(columns={"power": "Power"})
plot4paper(
    
    save_path=save_path,
    results=results_df,
    x="n_real",
    y="Power",
    hue="method",
    methods2plot=methods2plot,
    fig_type="line",
    # horizontal_line={"value": exp_params["alpha"][0], "legend": "requested alpha"}
)



print("Running type I error experiment")
print_exp_params(exp_params)
with open(os.path.join(save_path, "exp_params2.json"), "w", encoding="utf-8") as f:
    json.dump(exp_params, f, indent=2, sort_keys=True, ensure_ascii=False)
    f.write("\n")  # optional: newline at EOF
# real data
base_dir = "./CLIP-DC/imagenet/L22.H6"
pos_heatmaps = load_heatmaps(base_dir, class_ids=neg_class_id1)
neg_heatmaps = load_heatmaps(base_dir, class_ids=neg_class_id2)
abs_pos_heatmaps = np.abs(pos_heatmaps)*1000
abs_neg_heatmaps = np.abs(neg_heatmaps)*1000
real_data_a = abs_pos_heatmaps.mean(axis=(2, 3)).flatten()
real_data_b = abs_neg_heatmaps.mean(axis=(2, 3)).flatten()

# synth data
base_dir = "./CLIP-DC/flux/L22.H6"
pos_heatmaps = load_heatmaps(base_dir, class_ids=neg_class_id1)
neg_heatmaps = load_heatmaps(base_dir, class_ids=neg_class_id2)
abs_pos_heatmaps = np.abs(pos_heatmaps)*1000
abs_neg_heatmaps = np.abs(neg_heatmaps)*1000
synth_data_a = abs_pos_heatmaps.mean(axis=(2, 3)).flatten()
synth_data_b = abs_neg_heatmaps.mean(axis=(2, 3)).flatten()

# run experiments
results_df = run_multiple_experiments(real_data_a, real_data_b, synth_data_a, synth_data_b, **exp_params)
results_df = results_df.rename(columns={"power": "Type-I-Error"})

# save results
if not os.path.exists(save_path):
    os.makedirs(save_path, exist_ok=True)
results_df.to_parquet(os.path.join(save_path, "results_type_I_error.parquet"))
print(f"Results saved to: \n>>> {save_path}")
methods2plot = ["OnlyReal", "OnlySynth", "GESPI"]
plot4paper(
    save_path=save_path,
    results=results_df,
    x="n_real",
    y="Type-I-Error",
    hue="method",
    methods2plot=methods2plot,
    fig_type="bxp",
    horizontal_line={"value": exp_params["alpha"][0], "legend": "alpha"}
)
plot4paper(
    save_path=save_path,
    results=results_df,
    x="n_synth",
    y="Type-I-Error",
    hue="method",
    methods2plot=methods2plot,
    fig_type="line",
    horizontal_line={"value": exp_params["alpha"][0], "legend": "alpha"}
)
