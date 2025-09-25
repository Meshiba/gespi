import random
import numpy as np
import pandas as pd
import json
import os
from Bio.PDB import Superimposer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def get_run_description(**kwargs):
    desc_params = ['dataset', 'n_cal', 'n_cal_synt', 'epsilon', 'alpha', 'n_seeds']
    run_name = ''
    for k in desc_params:
        if k in kwargs.keys():
            run_name += k + '_'
            v = kwargs[k]
            if isinstance(v, list):
                v_str = [str(v_) for v_ in v]
                run_name += '-'.join(v_str)
            else:
                run_name += str(v)
            run_name += '_'
    return run_name.rstrip('_')


def get_real_synt_data(dataset, data_path, msa_path, th_indicator=3):
    with open(data_path, 'r') as f1, open(msa_path, 'r') as f2:
        data = json.load(f1)
        data_msa = json.load(f2)

    X_ind2protein_name = []
    X, y = [], []
    X_msa, y_msa = [], []
    skipped = []

    sum_risk, count_risk = 0, 0
    for protein_name, values in data.items():
        # Check if protein exists in file2 and has msa entries
        if protein_name not in data_msa or not data_msa[protein_name]:
            skipped.append(protein_name)
            continue

        msa_entries = data_msa[protein_name]
        if len(msa_entries) == 0:
            skipped.append(protein_name)
            continue

        # Check if protein has no real structure
        if values['real_structure'] is None or len(values['real_structure']) == 0:
            skipped.append(protein_name)
            continue

        # Append main protein data
        X_ind2protein_name.append(protein_name)
        risk, dropped_residues_ind = compute_risk_from_real_predicted_structure(values['real_structure'], values['predicted_structure'], protein_name,
                                                                                th_indicator=th_indicator)
        sum_risk += sum(risk)
        count_risk += len(risk)

        plddt_remaining = [score for i, score in enumerate(values['plddt']) if not i in dropped_residues_ind]
        if len(plddt_remaining) == 0:
            skipped.append(protein_name)
            continue
        X.append(plddt_remaining)
        y.append(risk)

        # Collect msa entries (for now just concatenate all msa sequences)
        msa_plddts = []
        msa_risks = []
        for msa_protein_name, msa_info in msa_entries.items():
            plddt = msa_info['plddt']
            pae = msa_info['pae']
            risk = compute_risk_from_pae(pae, th_indicator=th_indicator)
            if np.mean(risk) > 0.5:
                print(f'[INFO] skip msa protein {msa_protein_name}...')
                continue
            msa_plddts.append(plddt)
            msa_risks.append(risk)

        X_msa.append(msa_plddts)
        y_msa.append(msa_risks)

    # Print skipped proteins
    if skipped:
        print("Skipped proteins (missing or empty MSA):")
        for name in skipped:
            print(f" - {name}")
    return X_ind2protein_name, X, y, X_msa, y_msa


def eval_predictions(preds, X_real_test, y_real_test, seed, X_real_ind2protein_name, real_test_ind, alpha, method):
    risk_list, prop_abstain_list = [], []
    i = 0
    for y_row, mask_row in zip(y_real_test, preds):
        total = len(mask_row)
        num_zeros = mask_row.count(False)
        prop_abstain_list.append(num_zeros / total if total > 0 else None)

        # Compute average of y values where mask is True
        selected_values = [val for val, m in zip(y_row, mask_row) if m]
        if selected_values:
            avg = sum(selected_values) / len(y_row)
        else:
            avg = 0
        risk_list.append(avg)

    risk = sum(risk_list) / len(risk_list)
    prop_abstain = sum(prop_abstain_list) / len(prop_abstain_list)
    return risk, prop_abstain


def save_preds(save_path, X_real_ind2protein_name, preds, real_test_ind):
    for alpha_ in preds.keys():
        curr_save_path = save_path + f'/alpha_{alpha_}/'
        os.makedirs(curr_save_path, exist_ok=True)
        for i, mask_row in enumerate(preds[alpha_]):
            mask = np.array(mask_row)
            np.save(curr_save_path + f'{X_real_ind2protein_name[real_test_ind[i]]}.npy', mask)


def get_results(preds, X_real_test, y_real_test, method, alpha, epsilon, n_cal, n_cal_synt, dataset, lambda_hats, seed, X_real_ind2protein_name, real_test_ind, **kwargs):
    results = pd.DataFrame({})
    for alpha_ in preds.keys():
        risk, prop_abstain = eval_predictions(preds[alpha_], X_real_test, y_real_test, seed, X_real_ind2protein_name, real_test_ind, alpha=alpha_, method=method)
        curr_result_dict = {'Method': method, 'Abstain': prop_abstain, 'Risk': risk,
                            'alpha': alpha_,
                            'lambda_hat': lambda_hats[alpha_],
                            'n_cal': n_cal, 'n_cal_synt': n_cal_synt,
                            'dataset': dataset, 'epsilon': epsilon,
                            }
        for k,v in kwargs.items():
            if v is not None:
                curr_result_dict[k] = v
        curr_result = pd.DataFrame(curr_result_dict, index=[0])
        results = pd.concat([results, curr_result])
    return results


def get_data(dataset,
             X_real, y_real,
             X_synt, y_synt,
             n_cal=20, n_cal_synt=2000, random_state=2020, **kwargs):
    # generate data
    if X_real is None and y_real is None and X_synt is None and y_synt is None:
        raise ValueError(f'The get_data function currently does not support data generation for dataset {dataset}.')
    real_calib = None
    X_real_calib, y_real_calib = None, None
    X_real_test, y_real_test = None, None
    X_synt_calib, y_synt_calib = None, None
    rng = np.random.default_rng(random_state)
    if X_real is not None and n_cal > len(X_real):
        raise ValueError(f'Not enough real samples available: requested -> {n_cal} for calibration out of {len(X_real)} available.')
    
    if X_real is not None:
        real_indices = rng.permutation(len(X_real)).tolist()
        real_calib = real_indices[:n_cal]
        X_real_calib = [X_real[i] for i in real_calib]
        y_real_calib = [y_real[i] for i in real_calib]
        real_test = real_indices[n_cal:]
        X_real_test = [X_real[i] for i in real_test]
        y_real_test = [y_real[i] for i in real_test]
        if X_synt is not None:
            # choose the subset according to real_calib
            X_synt_subset = [X_synt[i] for i in real_calib]
            y_synt_subset = [y_synt[i] for i in real_calib]
            # flatten
            X_synt_subset_f = [inner for sublist in X_synt_subset for inner in sublist]
            y_synt_subset_f = [inner for sublist in y_synt_subset for inner in sublist]
            if n_cal_synt > len(X_synt_subset_f):
                print(f'Only {len(X_synt_subset_f)} synthetic points available for this calib-test split: requested -> {n_cal_synt}.')
            synt_calib = balanced_sample_indices(X_synt_subset, n_cal_synt)
            X_synt_calib = [X_synt_subset_f[i] for i in synt_calib]
            y_synt_calib = [y_synt_subset_f[i] for i in synt_calib]

    return real_test, X_real_calib, y_real_calib, X_real_test, \
            y_real_test, X_synt_calib, y_synt_calib


class FakeAtom:
    def __init__(self, coord):
        self._coord = coord
    def get_coord(self):
        return self._coord
    def transform(self, rot, tran):
        self._coord = np.dot(self._coord, rot) + tran


def get_predicted_distance_error_matrix(real_structure, predicted_structure, valid_indices):
    # Extract coordinate arrays
    real_atoms = [FakeAtom(real_structure[i]) for i in valid_indices]
    pred_atoms = [FakeAtom(predicted_structure[i]) for i in valid_indices]

    # Align structures
    sup = Superimposer()
    sup.set_atoms(real_atoms, pred_atoms)
    sup.apply(pred_atoms)
    # Extract aligned coordinates
    aligned_pred = [atom.get_coord() for atom in pred_atoms]
    real_filtered = [real_structure[i] for i in valid_indices]

    # Compute pairwise distances
    n = len(valid_indices)
    error_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist_real = np.linalg.norm(np.array(real_filtered[i]) - np.array(real_filtered[j]))
            dist_pred = np.linalg.norm(np.array(aligned_pred[i]) - np.array(aligned_pred[j]))
            error_matrix[i, j] = abs(dist_real - dist_pred)
    return error_matrix


def compute_risk_from_real_predicted_structure(real_structure, predicted_structure, protein_name=None, th_indicator=3):
    # Identify valid residues
    valid_indices = [i for i, (p, r) in enumerate(zip(predicted_structure, real_structure))
                     if p is not None and r is not None]
    dropped_residues_ind = [i for i in range(len(predicted_structure)) if i not in valid_indices]
    error_matrix = get_predicted_distance_error_matrix(real_structure, predicted_structure, valid_indices)

    pae_list = error_matrix.tolist()
    risk = compute_risk_from_pae(pae_list, th_indicator=th_indicator)
    return risk, dropped_residues_ind


def compute_risk_from_pae(pae_list, th_indicator=3):
    pae = np.array(pae_list, dtype=float)
    scores = np.mean(pae, axis=1)
    scores = (scores >= th_indicator).astype(float)
    return scores.tolist()


def balanced_sample_indices(list_of_lists, N):
    n_lists = len(list_of_lists)
    total_size = sum(len(lst) for lst in list_of_lists)
    N = min(N, total_size)  # cannot sample more than available elements

    # Distribute initial quotas evenly
    quotas = [N // n_lists] * n_lists
    for i in range(N % n_lists):
        quotas[i] += 1

    # Offsets: map local indices to global flattened indices
    offsets = [0] + [sum(len(lst) for lst in list_of_lists[:i+1]) for i in range(n_lists - 1)]

    sampled_indices = []
    already_sampled = [set() for _ in list_of_lists]

    leftover = 0
    remaining_lists = set(range(n_lists))
    remaining_quotas = quotas.copy()

    while remaining_lists and sum(remaining_quotas) > 0 and len(sampled_indices) < N:
        leftover = 0
        next_remaining = set()

        for i in remaining_lists:
            size = len(list_of_lists[i])
            quota = remaining_quotas[i]
            remaining_budget = N - len(sampled_indices)

            if remaining_budget <= 0:
                break

            # Only sample from indices not already chosen
            available_indices = list(set(range(size)) - already_sampled[i])
            take = min(quota, len(available_indices), remaining_budget)

            if take > 0:
                chosen = random.sample(available_indices, take)
                already_sampled[i].update(chosen)
                chosen_flat = [offsets[i] + idx for idx in chosen]
                sampled_indices.extend(chosen_flat)

            # Handle leftover quota if this list was too short
            if len(available_indices) < quota:
                leftover += quota - len(available_indices)

            # Reset quota for this round
            remaining_quotas[i] = 0

            # Keep list in play if it still has unused elements and budget remains
            if len(already_sampled[i]) < size and len(sampled_indices) < N:
                next_remaining.add(i)

        # Redistribute leftover quotas across lists that still have elements
        if leftover > 0 and next_remaining and len(sampled_indices) < N:
            remaining_budget = N - len(sampled_indices)
            add_quota = leftover // len(next_remaining)
            extra = leftover % len(next_remaining)
            for idx, j in enumerate(next_remaining):
                remaining_quotas[j] += min(
                    remaining_budget, add_quota + (1 if idx < extra else 0)
                )

        remaining_lists = next_remaining

    return sampled_indices
