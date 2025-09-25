import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import glob
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']

palette4fig = {'CRC': 'red', 'CRC (synth)': 'orange', 'GESPI': 'dodgerblue'}
desc4paper_dict = {'n_cal': r'$m$', 'alpha': r'$\alpha$',
                   'epsilon': r'$\varepsilon', 'lambda_hat': r'$\hat{\lambda}$'}
method2legend = {
                 'GESPI': 'GESPI', 'CRC (synth)': 'OnlySynth', 'CRC': 'OnlyReal',
                 }
method2marker = {'GESPI': 'o', 'CRC (synth)': 'D', 'CRC': '^'}
hue_order = ['CRC', 'CRC (synth)', 'GESPI']


def desc4paper(x):
    if x in desc4paper_dict.keys():
        return desc4paper_dict[x]
    else:
        return x


def plot4paper(save_path, results, x=None, hue='Method', y='Coverage',
               methods2plot=None,
               alpha=0.1, epsilon=0.05, showmeans=True):
    font_size = 20
    font_size_ticks = font_size - 3
    plt.rc('legend', fontsize=font_size)
    if methods2plot is None:
        methods2plot = set(results['Method'].values)
    results = results.copy().reset_index()
    if x is None or x == hue:
        results = results[[hue, y]]
    else:
        results = results[[x, hue, y]]
    results_ = results.loc[results['Method'].isin(methods2plot)]
    results_ = results_.replace([np.inf, -np.inf], np.nan)
    results_ = results_.dropna(inplace=False)
    if results_.empty:
        print('Results are empty after dropping None and inf values --- skipping plot generation...')
        return
    if x == 'Method':
        fig = plt.figure(figsize=([5, 4]))
    elif x is None:
        fig = plt.figure(figsize=([3, 4]))
    else:
        fig = plt.figure(figsize=([9, 4]))

    ax = fig.add_subplot(111)
    hue_order_curr = [m for m in hue_order if m in methods2plot]
    for m in methods2plot:
        if not m in hue_order_curr:
            hue_order_curr.append(m)
    default_palette = sns.color_palette('PuBuGn', len(hue_order_curr))
    curr_palette = {}
    for i, m in enumerate(hue_order_curr):
        if m in palette4fig.keys():
            curr_palette[m] = palette4fig[m]
        else:
            curr_palette[m] = default_palette[i]
    sns.boxplot(results_, x=x, hue=hue, y=y, palette=curr_palette, ax=ax, hue_order=hue_order_curr, width=0.5)
    if showmeans:
        hue_levels = hue_order_curr
        if x is None:
            category_levels = [1]
        else:
            category_levels = list(results_[x].unique())
        offsets = np.linspace(-0.17, 0.17, len(hue_levels))  # Adjust for dodge
        if x == hue:
            offsets = [0,] * len(hue_levels)
        if len(results_[hue].unique()) == 1:
            offsets = [0,] * len(hue_levels)
        for i, category in enumerate(category_levels):
            for j, hue_ in enumerate(hue_levels):
                if x is None:
                    subset = results_[(results_[hue] == hue_)]
                else:
                    subset = results_[(results_[x] == category) & (results_[hue] == hue_)]
                if not subset.empty:
                    mean_value = subset[y].mean()  # Compute mean
                    x_position = i + offsets[j]  # Adjust x position for dodge
                    ax.scatter(x_position, mean_value, color=curr_palette[hue_], edgecolor='black', s=100, zorder=3, marker=method2marker[hue_])
    if y == 'Risk':
        if x != 'alpha':
            ax.axhline(alpha, linestyle='dashed', color='black', label=r'$\alpha$')
            ax.axhline(alpha+epsilon, linestyle='dashed', color='gray', label=r'$\alpha + \varepsilon$')
        else:
            xticks = np.array(ax.get_xticks())  # Category positions
            unique_xs = results_[x].unique()
            for i, x_ in enumerate(xticks):
                plt.hlines(float(unique_xs[i]), x_-0.45, x_+0.45, colors='black', linestyles='dashed')
                plt.hlines(float(unique_xs[i])+epsilon, x_-0.45, x_+0.45, colors='gray', linestyles='dashed')
            plt.plot([], [], color='black', linestyle='dashed', label=r'$\alpha$')
            plt.plot([], [], color='gray', linestyle='dashed', label=r'$\alpha + \varepsilon$')

    if x is None:
        ax.set_box_aspect(1.2)
        plt.margins(x=0.5)
    plt.tick_params(axis='both', which='major', labelsize=font_size_ticks)
    ax.set_xlabel(desc4paper(x), fontsize=font_size)
    ax.set_ylabel(desc4paper(y), fontsize=font_size)
    fig.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    labels = [method2legend[x] if x in method2legend.keys() else x for x in labels]
    plt.legend(handles, labels, loc='center left', bbox_to_anchor=(1.04, 0.5))
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(save_path + '/' + y + '.pdf', bbox_inches='tight')
    ax.get_legend().remove()
    plt.savefig(save_path + '/' + y + '_no_legend.pdf', bbox_inches='tight')


def filter_and_plot(save_path, results, x='Method', methods2plot=None, alpha=0.1, epsilon=0.05, **kwargs):
    curr_results = results.copy()
    for k, v in kwargs.items():
        if isinstance(v, list):
            curr_results = curr_results[curr_results[k].astype(str).isin(v)]
        else:
            curr_results = curr_results[curr_results[k].astype(str) == str(v)]
    if x != 'alpha':
        curr_results = curr_results[curr_results['alpha'].astype(float).astype(str) == str(float(alpha))]
    curr_results = curr_results[curr_results['epsilon'].astype(float).astype(str) == str(float(epsilon))]

    y = 'Abstain'
    plot4paper(save_path, curr_results, y=y, x=x, methods2plot=methods2plot, alpha=alpha, epsilon=epsilon, showmeans=True)
    plt.close()
    y = 'lambda_hat'
    plot4paper(save_path, curr_results, y=y, x=x, methods2plot=methods2plot, alpha=alpha, epsilon=epsilon, showmeans=True)
    plt.close()
    y = 'Risk'
    plot4paper(save_path, curr_results, y=y, x=x, methods2plot=methods2plot, alpha=alpha, epsilon=epsilon, showmeans=True)
    plt.close()


def load_results(results_dir):
    results = pd.DataFrame({})
    files = glob.glob(os.path.join(results_dir, 'results/results.pkl'))
    for f in files:
        curr_results = pd.read_pickle(f)
        results = pd.concat([results, curr_results], ignore_index=True)
    return results


def load_and_plot(save_path, results_dir, x='Method', methods2plot=None, to_table=False, alpha=0.05, epsilon=0.02, **kwargs):
    results = load_results(results_dir)
    results = results[results['alpha'] < 10]
    return filter_and_plot(save_path, results, x, methods2plot=methods2plot, alpha=alpha, epsilon=epsilon, **kwargs)
