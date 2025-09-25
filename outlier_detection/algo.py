import numpy as np
from statsmodels.stats.multitest import multipletests


def analyze_performance(rejections, test_y, fwer=False, n_test_batches=20):
    if fwer:
        test_y_batches = np.array_split(test_y, n_test_batches)
        total_fwer, total_power, total_type1 = 0, 0, 0
        for i in range(n_test_batches):
            curr_rejection = rejections[i]
            curr_y = test_y_batches[i]
            power_, type1_, fwer_ = analyze_performance(curr_rejection, curr_y, fwer=False)
            total_fwer += fwer_
            total_power += power_
            total_type1 += type1_
        power = float(total_power / n_test_batches)
        type1 = float(total_type1 / n_test_batches)
        fwer_ = float(total_fwer / n_test_batches)
        return power, type1, fwer_
    n_outliers = np.sum(test_y == 1)
    n_false_discoveris = np.sum(test_y[rejections] == 0)
    n_true_discoveries = np.sum(test_y[rejections] == 1)
    assert n_true_discoveries + n_false_discoveris == len(rejections)
    power = n_true_discoveries / n_outliers if n_outliers else 1
    type1 = n_false_discoveris / (len(test_y) - n_outliers)
    fwer_ = int(n_false_discoveris > 0)
    return power, type1, fwer_


def compute_conformal_pvalues(null_statistics, test_statistic):
    return (1 + np.sum(null_statistics.reshape((1, -1)) >= test_statistic.reshape((-1, 1)), axis=1)) / (len(null_statistics)+1)


def get_rejections_indices_fwer(calibration_scores, test_scores, level, epsilon=0.01, method='', n_test_batches=20):
    threshold = None
    # divide test set into batches and test each batch separately
    if len(test_scores) % n_test_batches:
        raise ValueError(f"Test set size ({len(test_scores)}) must be divisible by the number of test batches ({n_test_batches}).")
    test_batches = np.array_split(test_scores, n_test_batches)
    all_rejections_indices = []
    for i in range(n_test_batches):
        curr_test_scores = test_batches[i]
        if method == 'GESPI':
            clean_scores, cont_scores = calibration_scores
            cont_clean_scores = np.concatenate([cont_scores, clean_scores], axis=0)
            pvals_real = compute_conformal_pvalues(clean_scores, curr_test_scores)
            pvals_comb = compute_conformal_pvalues(cont_clean_scores, curr_test_scores)
            # compute rejection set for real at level alpha
            reject_real, _, _, _ = multipletests(pvals_real, alpha=level, method='simes-hochberg')
            rejections_indices_real = np.where(reject_real)[0]
            # compute rejection set for real at level alpha+epsilon
            reject_real_e, _, _, _ = multipletests(pvals_real, alpha=level+epsilon, method='simes-hochberg')
            rejections_indices_real_e = np.where(reject_real_e)[0]
            #  compute rejection set for synth+real at level alpha
            reject_comb, _, _, _ = multipletests(pvals_comb, alpha=level, method='simes-hochberg')
            rejections_indices_comb = np.where(reject_comb)[0]
            # intersection between real_e and comb
            rejections_indices_ = np.intersect1d(rejections_indices_real_e, rejections_indices_comb)
            # union
            rejections_indices = np.union1d(rejections_indices_, rejections_indices_real)
        else:
            # compute conformal p-values
            pvals = compute_conformal_pvalues(calibration_scores, curr_test_scores)
            # apply fwer control
            reject, pvals_corrected, _, _ = multipletests(pvals, alpha=level, method='simes-hochberg')
            rejections_indices = np.where(reject)[0]
        all_rejections_indices.append(rejections_indices)
    return all_rejections_indices, threshold


def get_rejections_indices(calibration_scores, test_scores, level, epsilon=0.01, method='', fwer=False, n_test_batches=20):
    if fwer:
        return get_rejections_indices_fwer(calibration_scores=calibration_scores, test_scores=test_scores, level=level, epsilon=epsilon, method=method, n_test_batches=n_test_batches)
    if method == 'GESPI':
        clean_scores, cont_scores = calibration_scores
        # compute the threshold on the clean and contaminated sets
        clean_scores = clean_scores.reshape((-1,))
        q_ind_clean = int(np.ceil((1-level) * (clean_scores.shape[0] + 1)))
        q_ind_clean_e = int(np.ceil((1-level-epsilon) * (clean_scores.shape[0] + 1)))
        clean_scores_sorted = np.sort(clean_scores, axis=0)
        if q_ind_clean > len(clean_scores):
            threshold_clean = np.inf
        else:
            threshold_clean = clean_scores_sorted[q_ind_clean-1]
        if q_ind_clean_e > len(clean_scores):
            threshold_clean_e = np.inf
        else:
            threshold_clean_e = clean_scores_sorted[q_ind_clean_e-1]
        cont_scores = cont_scores.reshape((-1,))
        # concatenate cont and clean
        cont_clean_scores = np.concatenate([cont_scores, clean_scores], axis=0)
        q_ind_cont = int(np.ceil((1-level) * (cont_clean_scores.shape[0] + 1)))
        cont_clean_scores_sorted = np.sort(cont_clean_scores, axis=0)
        if q_ind_cont > len(cont_clean_scores):
            threshold_cont = np.inf
        else:
            threshold_cont = cont_clean_scores_sorted[q_ind_cont-1]
        threshold = np.min([np.max([threshold_cont, threshold_clean_e]), threshold_clean])
    else:
        calibration_scores = calibration_scores.reshape((-1,))
        # compute the (1-level) quantile of the calibration scores
        q_ind = int(np.ceil((1-level) * (calibration_scores.shape[0] + 1)))
        # sort calibration scores
        calibration_scores_sorted = np.sort(calibration_scores, axis=0)
        if q_ind > len(calibration_scores):
            threshold = np.inf
        else:
            threshold = calibration_scores_sorted[q_ind-1]
    test_scores = test_scores.reshape((-1,))
    rejections_indices = np.argwhere(test_scores > threshold)
    return rejections_indices, threshold


def get_naive_trimmed_calibration_set(calib_set, calib_y, trim=0.05):
    calib_set_sorted = np.sort(calib_set, axis=0)
    if int(len(calib_set) * trim) > 0:
        model_threshold = calib_set_sorted[-1 * int(len(calib_set) * trim)]
    else:
        model_threshold = np.inf
    our_calib_set = calib_set[calib_set < model_threshold]
    our_calib_y = calib_y[calib_set < model_threshold]
    trimmed_label_samples = calib_y[calib_set >= model_threshold]
    n_trimmed = len(calib_set) - len(our_calib_set)
    return our_calib_set, our_calib_y, trimmed_label_samples, n_trimmed, model_threshold


def get_calibration_set(method, initial_cal, initial_calib_set, calib_set, calib_y, p_trim):
    curr_calib_set, curr_calib_y = None, None
    if method == 'OnlyReal':
        curr_calib_set = initial_calib_set
        curr_calib_y = np.zeros(len(initial_calib_set))
    elif method == 'GESPI':
        _calib_set = calib_set
        _calib_y = calib_y
        curr_calib_set, curr_calib_y, _, _, _ = get_naive_trimmed_calibration_set(
                                                                                    _calib_set,
                                                                                    _calib_y,
                                                                                    trim=p_trim)
        curr_calib_set = (initial_calib_set, curr_calib_set)
        curr_calib_y = (np.zeros(len(initial_calib_set)), curr_calib_y)
    elif method == 'OnlySynth':
        _calib_set = calib_set
        _calib_y = calib_y
        curr_calib_set, curr_calib_y, _, _, _ = get_naive_trimmed_calibration_set(
                                                                                    _calib_set,
                                                                                    _calib_y,
                                                                                    trim=p_trim)
    elif method == 'Oracle':
        curr_calib_set = calib_set[calib_y == 0]
        curr_calib_y = np.zeros(len(curr_calib_set))
        # concatenate the initial calib
        if len(initial_calib_set):
            curr_calib_set = np.concatenate([curr_calib_set, initial_calib_set], axis=0)
            curr_calib_y = np.concatenate([curr_calib_y, np.zeros(len(initial_calib_set))], axis=0)
    return curr_calib_set, curr_calib_y

