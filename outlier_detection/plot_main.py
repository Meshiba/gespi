import argparse
import os
from utils_plot import plot_xy
import pandas as pd
import numpy as np


def get_data(file_path):
    results = pd.read_pickle(file_path)
    return results


def plot_figures(results, x, y, save_path=None, filter_={}, file_desc='', fwer=False):
    for k,v in filter_.items():
        results = results[results[k].astype(str) == str(v)]
    if results.empty:
        print('Results dataframe is empty... exit')
        return
    # plot for every level
    all_levels = np.unique(results['level'].values)
    for level in all_levels:
        curr_results = results.copy()
        curr_results = curr_results[curr_results['level'] == level]
        plot_xy(curr_results, x=x, y=y, level=None, save_path=os.path.join(save_path, f'level_{level}'), extract_data=True, file_desc=file_desc, fwer=fwer)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dir', type=str, nargs='+', default='./results/')
    parser.add_argument('--plot_dir', type=str, default='./plots/')
    parser.add_argument('--fwer', action='store_true', help='Plot FWER.')
    parser.add_argument('--x', type=str, default='dataset')
    parser.add_argument('--y', type=str, nargs='+', default=None)
    parser.add_argument('--filter_k', type=str, nargs='+', default=[])
    parser.add_argument('--filter_v', nargs='+', default=[])
    parser.add_argument('--file_desc', type=str, default='', help='Suffix to append to the filename for the plot output.')
    args = parser.parse_args()
    if len(args.filter_k) != len(args.filter_v):
        raise ValueError('The length of filter keys and values must be the same.')
    return args


def main(args):
    filter_dict = {}
    for i in range(len(args.filter_k)):
        filter_dict[args.filter_k[i]] = args.filter_v[i]
    all_results = pd.DataFrame({})
    if not isinstance(args.result_dir, list):
        args.result_dir = [args.result_dir]
    result_files = []
    for res_dir in args.result_dir:
        result_files.extend([os.path.join(res_dir, f) for f in os.listdir(res_dir)])
    for f in result_files:
        results = get_data(f)
        all_results = pd.concat([all_results, results])
    plot_figures(all_results, x=args.x, y=args.y, save_path=args.plot_dir, filter_=filter_dict,
                    file_desc=args.file_desc, fwer=args.fwer)


if __name__ == "__main__":
    args = get_args()
    main(args)

