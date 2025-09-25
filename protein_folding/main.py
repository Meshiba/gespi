import argparse
import os
from experiments.utils import load_config
from main_func import run_comparison_parallel
from utils import get_real_synt_data, get_run_description
from utils_plot import filter_and_plot


def main(config_path, save_path, **kwargs):
    data_params, params = load_config(config_path)
    X_real_ind2protein_name, X_real, y_real, \
    X_synt, y_synt = get_real_synt_data(data_params['dataset'],
                                        data_params['data_dir'],
                                        data_params['msa_dir'])
    for i, curr_params in enumerate(params):
        # override parameters
        for k,v in kwargs.items():
            if k in curr_params.keys():
                type_ = type(curr_params[k])
                if type_ is list:
                    type_ = type(curr_params[k][0])
                if isinstance(v, list):
                    v_ = [type_(elem) for elem in v]
                    curr_params[k] = v_
                else:
                    curr_params[k] = type_(v)
            else:
                curr_params[k] = v

        # results dir
        curr_save_path = os.path.join(save_path, get_run_description(**curr_params, **data_params))
        os.makedirs(curr_save_path + '/results/', exist_ok=True)
        results = run_comparison_parallel(X_real_ind2protein_name,
                                          X_real=X_real, y_real=y_real,
                                          X_synt=X_synt, y_synt=y_synt,
                                          save_path=curr_save_path,
                                          **curr_params, **data_params)
        # save results
        results.to_pickle(curr_save_path + '/results/results.pkl')
        # plot results
        os.makedirs(curr_save_path + '/plots/', exist_ok=True)
        for alpha_ in curr_params['alpha']:
            os.makedirs(curr_save_path + '/plots/' + f'alpha_{alpha_}/', exist_ok=True)
            filter_and_plot(save_path=curr_save_path + '/plots/' + f'alpha_{alpha_}/', results=results,
                            methods2plot=curr_params['methods'], alpha=alpha_, epsilon=curr_params['epsilon'])


def get_args():
    parser = argparse.ArgumentParser(description="Run experiments.")
    parser.add_argument("-c", "--config_path", help="Path to configuration YAML file")
    parser.add_argument("-s", "--save_path", required=True, help="Path to save results")
    parser.add_argument('kwargs', nargs="*", help="Additional key-value pairs (override config run_params)")

    args = parser.parse_args()
    kwargs = dict(arg.split('=') for arg in args.kwargs if '=' in arg)
    if args.config_path is not None and not os.path.exists(args.config_path):
        raise ValueError('Config file does not exist.')
    return args, kwargs


if __name__ == "__main__":
    args, kwargs = get_args()
    main(args.config_path, args.save_path, **kwargs)
