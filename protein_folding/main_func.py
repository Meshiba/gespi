import random
from tqdm import tqdm
import pandas as pd
import numpy as np
from multiprocessing import Pool
from utils import set_seed, get_results, get_data
from calibration import GESPI, CRC, CRCsynt
method2objects = {'GESPI': GESPI, 'CRC': CRC, 'CRC (synth)': CRCsynt}


def map_run_comparison(kwargs):
    return run_comparison(**kwargs)


def run_comparison_parallel(X_real_ind2protein_name, X_real, y_real, X_synt, y_synt, **kwargs):
    distribute = kwargs.get('distribute', False)
    if distribute:
        set_seed(kwargs['seed'])
        seed_list = random.sample(range(1, 999999), kwargs['n_seeds'])
        base_params = kwargs.copy()
        base_params['n_seeds'] = 1
        base_params['X_real_ind2protein_name'] = X_real_ind2protein_name
        base_params['X_real'] = X_real
        base_params['y_real'] = y_real
        base_params['X_synt'] = X_synt
        base_params['y_synt'] = y_synt
        try:
            del base_params['distribute']     # not necessary
            del base_params['num_processes']
        except:
            pass
        params_list = []
        for seed_ in seed_list:
            curr_params = base_params.copy()
            curr_params['seed'] = seed_
            params_list.append(curr_params)
        with Pool(int(kwargs.get('num_processes', 16))) as pool:
            results_list = list(tqdm(pool.imap(map_run_comparison, params_list), total=kwargs['n_seeds']))

        results = pd.DataFrame({})
        for result_ in results_list:
            results = pd.concat([results, result_])
    else:
        results = run_comparison(X_real_ind2protein_name,
                                 X_real=X_real, y_real=y_real,
                                 X_synt=X_synt, y_synt=y_synt,
                                 **kwargs)
    return results


def run_comparison(X_real_ind2protein_name,
                   X_real, y_real, X_synt, y_synt,
                   n_cal=20, n_cal_synt=2000,
                   dataset='',
                   alpha=0.1, epsilon=0.05,
                   **kwargs):
    if kwargs['methods'] is None:
        kwargs['methods'] = ['GESPI', 'CRC', 'CRC (synth)']
    results = pd.DataFrame({})
    set_seed(kwargs['seed'])
    if kwargs['n_seeds'] == 1:
        seed_list = [kwargs['seed']]
    else:
        seed_list = random.sample(range(1, 999999), kwargs['n_seeds'])
    for i, seed_ in enumerate(tqdm(seed_list)):
        real_test_ind, X_real_calib, y_real_calib, X_real_test, \
        y_real_test, X_synt_calib, y_synt_calib = get_data(dataset=dataset,
                                                            n_cal=n_cal,
                                                            n_cal_synt=n_cal_synt,
                                                            random_state=seed_,
                                                            X_real=X_real, y_real=y_real,
                                                            X_synt=X_synt, y_synt=y_synt,
                                                            **kwargs
                                                            )
        # add noise
        noise_level = (10**-15)
        X_real_calib = [np.array(sublist, dtype=float) + np.random.normal(0, 1, size=len(sublist)) * noise_level
                        for sublist in X_real_calib]
        X_real_calib = [arr.tolist() for arr in X_real_calib]
        X_real_test = [np.array(sublist, dtype=float) + np.random.normal(0, 1, size=len(sublist)) * noise_level
                        for sublist in X_real_test]
        X_real_test = [arr.tolist() for arr in X_real_test]
        X_synt_calib = [np.array(sublist, dtype=float) + np.random.normal(0, 1, size=len(sublist)) * noise_level
                        for sublist in X_synt_calib]
        X_synt_calib = [arr.tolist() for arr in X_synt_calib]

        for method in kwargs['methods']:
            calibrator = method2objects[method](method_name=method, random_state=seed_,
                                                X_calib=X_real_calib, y_calib=y_real_calib,
                                                X_synt_calib=X_synt_calib, y_synt_calib=y_synt_calib,
                                                alpha=alpha, epsilon=epsilon,
                                                dataset=dataset,  **kwargs)
            preds = calibrator.predict(X_real_test)
            curr_result = get_results(preds, X_real_test, y_real_test, method,
                                      alpha, epsilon, n_cal, n_cal_synt, dataset,
                                      lambda_hats=calibrator.lambda_hats,
                                      seed=seed_, X_real_ind2protein_name=X_real_ind2protein_name, real_test_ind=real_test_ind
                                      )
            results = pd.concat([results, curr_result])
    return results

