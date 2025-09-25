import argparse

import json
import os
import pickle
import numpy as np
from scipy.stats import binomtest, binom
from typing import List, Dict, Tuple
import random
import pandas as pd
from tqdm import tqdm
from scipy.special import comb
from utils import set_seed, get_run_description, load_config, get_model_desc
from utils_plot import plot


def load_formatted_results(path: str, offset: int = 0) -> Dict[str, Dict]:
    """
    Load formatted results into a dict indexed by batch_id.
    """
    with open(path, "r") as f:
        results = json.load(f)

    formatted_results = {}
    for r in results:
        new_batch_id = int(r["batch_id"]) + offset
        r["batch_id"] = new_batch_id  # update the dict itself
        formatted_results[str(new_batch_id)] = r
    return formatted_results


def get_common_prompts(res1: Dict[str, Dict], res2: Dict[str, Dict]) -> List[str]:
    """
    Find batch_ids that appear in both models.
    """
    return sorted(list(set(res1.keys()) & set(res2.keys())))


def compute_model_wins(
    res1: Dict[str, Dict],
    res2: Dict[str, Dict],
    common_batches: List[str],
) -> Tuple[int, int, int]:
    """
    Compare two models and count model1 wins, model2 wins, and ties.
    """
    model1_wins, model2_wins, ties = 0, 0, 0
    for batch_id in common_batches:
        correct1 = res1[batch_id]["is_correct"]
        correct2 = res2[batch_id]["is_correct"]

        if correct1 > correct2:
            model1_wins += 1
        elif correct2 > correct1:
            model2_wins += 1
        else:
            ties += 1
    return model1_wins, model2_wins, ties


def binomial_test_wins(model1_wins: int, model2_wins: int, U: float) -> float:
    total = model1_wins + model2_wins
    if total == 0:
        return 1.0  # can't conclude anything if no differences
    p_value_ = binomtest(model1_wins, n=total, p=0.5, alternative="greater").pvalue
    exact = binom.pmf(model1_wins, n=total, p=0.5)
    p_value = (p_value_ - exact) + U * exact
    return p_value


def run_one_evaluation(res1: Dict, res2: Dict, common_batches: List[str], U: float):
    """
    Perform evaluation between two models.
    """
    model1_wins, model2_wins, ties = compute_model_wins(res1, res2, common_batches)
    p_value = binomial_test_wins(model1_wins, model2_wins, U)
    return p_value, model1_wins, model2_wins, ties


def run_evaluation(
    res1: Dict,
    res2: Dict,
    common_batches: List[str],
    res1_synt: Dict,
    res2_synt: Dict,
    common_batches_synt: List[str],
    n_trials: int = 100,
    sample_fraction: float = 0.7,
    n_synt: int = 500,
    alpha: float = 0.05,
    epsilon: float = 0.02,
    seed: int = 42,
):
    """
    Perform repeated evaluations on random subsets.
    Returns empirical distributions of power and type-I error.
    """
    real_pvalues = []
    synt_pvalues = []
    synt_real_pvalues = []
    sanity_pvalues = []
    synt_sanity_pvalues = []
    synt_real_sanity_pvalues = []

    n_samples = int(len(common_batches) * sample_fraction)
    params_dict = {'alpha': alpha, 'epsilon': epsilon, 'n_samples': n_samples, 'n_synt': n_synt, 'n_trials': n_trials}

    set_seed(seed)
    # shuffle
    shuffled_res1, shuffled_res2 = {}, {}
    for batch_id in common_batches:
        if random.random() < 0.5:
            shuffled_res1[batch_id], shuffled_res2[batch_id] = res1[batch_id], res2[batch_id]
        else:
            shuffled_res1[batch_id], shuffled_res2[batch_id] = res2[batch_id], res1[batch_id]
    shuffled_res1_synt, shuffled_res2_synt = {}, {}
    for batch_id in common_batches_synt:
        if random.random() < 0.5:
            shuffled_res1_synt[batch_id], shuffled_res2_synt[batch_id] = res1_synt[batch_id], res2_synt[batch_id]
        else:
            shuffled_res1_synt[batch_id], shuffled_res2_synt[batch_id] = res2_synt[batch_id], res1_synt[batch_id]

    seed_list = random.sample(range(1, 999999), n_trials)
    for seed_ in tqdm(seed_list):
        set_seed(seed_)
        sampled_batches = random.sample(common_batches, n_samples)
        sampled_batches_synt = random.sample(common_batches_synt, n_synt)
        U = np.random.rand()

        # Real evaluation
        p_eval, _, _, _ = run_one_evaluation(res1, res2, sampled_batches, U)
        real_pvalues.append(p_eval)
        p_eval_synt_real, _, _, _ = run_one_evaluation({**res1_synt, **res1}, {**res2_synt, **res2}, sampled_batches_synt + sampled_batches, U)
        synt_real_pvalues.append(p_eval_synt_real)
        p_eval_synt, _, _, _ = run_one_evaluation(res1_synt, res2_synt, sampled_batches_synt, U)
        synt_pvalues.append(p_eval_synt)

        # Sanity check
        sanity_p, _, _, _ = run_one_evaluation(shuffled_res1, shuffled_res2, sampled_batches, U)
        sanity_pvalues.append(sanity_p)
        synt_real_sanity_p, _, _, _ = run_one_evaluation({**shuffled_res1_synt, **shuffled_res1}, {**shuffled_res2_synt, **shuffled_res2}, sampled_batches_synt + sampled_batches, U)
        synt_real_sanity_pvalues.append(synt_real_sanity_p)
        synt_sanity_p, _, _, _ = run_one_evaluation(shuffled_res1_synt, shuffled_res2_synt, sampled_batches_synt, U)
        synt_sanity_pvalues.append(synt_sanity_p)

    rejectios_alpha = np.array(real_pvalues) <= alpha
    synt_real_rejectios_alpha = np.array(synt_real_pvalues) <= alpha
    synt_rejectios_alpha = np.array(synt_pvalues) <= alpha
    rejectios_alpha_e = np.array(real_pvalues) <= alpha + epsilon
    rejectios_gespi = (synt_real_rejectios_alpha & rejectios_alpha_e) | rejectios_alpha
    power = np.mean(rejectios_alpha)
    power_synt = np.mean(synt_rejectios_alpha)
    power_gespi = np.mean(rejectios_gespi)

    # sanity check
    rejectios_alpha = np.array(sanity_pvalues) <= alpha
    synt_real_rejectios_alpha = np.array(synt_real_sanity_pvalues) <= alpha
    synt_rejectios_alpha = np.array(synt_sanity_pvalues) <= alpha
    rejectios_alpha_e = np.array(sanity_pvalues) <= alpha + epsilon
    rejectios_gespi = (synt_real_rejectios_alpha & rejectios_alpha_e) | rejectios_alpha
    type1_error = np.mean(rejectios_alpha)
    type1_error_synt = np.mean(synt_rejectios_alpha)
    type1_error_gespi = np.mean(rejectios_gespi)

    results = pd.DataFrame([{**params_dict, 'Method': 'OnlyReal', 'Power': power, 'Type-I-Error': type1_error},
                            {**params_dict, 'Method': 'OnlySynth', 'Power': power_synt, 'Type-I-Error': type1_error_synt},
                            {**params_dict, 'Method': 'GESPI', 'Power': power_gespi, 'Type-I-Error': type1_error_gespi},
                            ])
    return results


def main(save_path, model1_path, model1_path_synt, model1_name, model2_path, model2_path_synt, model2_name,
         alpha=0.05, epsilon=0.02, n_trials=100, n_outer_runs=50, sample_fraction=0.5, n_synt=500, seed=42, **kwargs):
    output_path = os.path.join(save_path, get_run_description(model1_name=model1_name, model2_name=model2_name,
                                                              alpha=alpha, epsilon=epsilon,
                                                              n_trials=n_trials, n_outer_runs=n_outer_runs,
                                                              sample_fraction=sample_fraction, n_synt=n_synt,
                                                              **kwargs))

    # Load results
    res1 = load_formatted_results(model1_path)
    res1_synt = load_formatted_results(model1_path_synt, offset=1000)
    res2 = load_formatted_results(model2_path)
    res2_synt = load_formatted_results(model2_path_synt, offset=1000)
    common_batches = get_common_prompts(res1, res2)
    common_batches_synt = get_common_prompts(res1_synt, res2_synt)

    # Run repeated evaluation (with power + type-I estimation)
    all_results = pd.DataFrame({})
    set_seed(seed)

    seed_list = random.sample(range(1, 999999), n_outer_runs)
    for seed_ in seed_list:
        results = run_evaluation(res1, res2, common_batches, res1_synt, res2_synt, common_batches_synt,
                                n_trials=n_trials, sample_fraction=sample_fraction, n_synt=n_synt,
                                alpha=alpha, epsilon=epsilon, seed=seed_)
        all_results = pd.concat([all_results, results])

    # add model/dataset desc to results
    all_results['dataset_name'] = kwargs.get('dataset_name', '')
    all_results['dataset_synt_name'] = kwargs.get('dataset_synt_name', '')
    all_results['model1_name'] = get_model_desc(model1_name)
    all_results['model2_name'] = get_model_desc(model2_name)
    all_results['model1_vs_model2'] = get_model_desc(model1_name) + ' vs. ' + get_model_desc(model2_name)
    os.makedirs(output_path + '/results/', exist_ok=True)
    with open(output_path + '/results/results.pkl', "wb") as f:
        pickle.dump(all_results, f)
    # plot
    os.makedirs(output_path + '/plots/', exist_ok=True)
    plot(results=all_results, save_path=output_path + '/plots/', hue=None, x='Method', y='Power',
                     alpha=alpha, epsilon=epsilon, showmeans=True, methods2plot=['OnlyReal', 'OnlySynth', 'gespi'])
    plot(results=all_results, save_path=output_path + '/plots/', hue=None, x='Method', y='Type-I-Error',
                     alpha=alpha, epsilon=epsilon, showmeans=True, methods2plot=['OnlyReal', 'OnlySynth', 'gespi'])


def get_args():
    parser = argparse.ArgumentParser(description="Run experiments.")
    parser.add_argument("-s", "--save_path", required=True, help="Path to save results and plots.")
    parser.add_argument("-c", "--config_path", default=None, help="Path to config file.")
    args, remaining_args = parser.parse_known_args()
    if args.config_path is not None:
        save_path = args.save_path
        args = load_config(args.config_path)
        args.save_path = save_path
    else:
        parser.add_argument("--model1_path", type=str, required=True, help="Path to first model results.")
        parser.add_argument("--model1_path_synt", type=str, required=True, help="Path to first model synthetic results.")
        parser.add_argument("--model1_name", type=str, required=True, help="First model name.")
        parser.add_argument("--model2_path", type=str, required=True, help="Path to second model results.")
        parser.add_argument("--model2_path_synt", type=str, required=True, help="Path to second model synthetic results.")
        parser.add_argument("--model2_name", type=str, required=True, help="Second model name.")
        parser.add_argument("--dataset_name", type=str, required=True, help="Real dataset name.")
        parser.add_argument("--dataset_synt_name", type=str, required=True, help="Synthetic dataset name.")
        parser.add_argument("--n_trials", type=int, default=50, help="Number of evaluation trials.")
        parser.add_argument("--n_outer_runs", type=int, default=50, help="Number of outer evaluation runs.")
        parser.add_argument("--sample_fraction", type=float, default=0.5,
                            help="Fraction of data sampled per trial.")
        parser.add_argument("--n_synt", type=int, default=500, help="Number of synthetic samples.")
        parser.add_argument("--alpha", type=float, default=0.05, help="Significant level.")
        parser.add_argument("--epsilon", type=float, default=0.02)
        args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    main(**vars(args))

