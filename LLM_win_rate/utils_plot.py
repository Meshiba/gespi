import os
import numpy as np
import pandas as pd
import seaborn as sns
import glob
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
palette4fig = {'OnlyReal': 'red', 'OnlySynth': 'orange', 'GESPI': 'dodgerblue'}
desc4paper_dict = {'model1_vs_model2': 'Models'}
method2legend = {
                 'GESPI': 'GESPI', 'OnlySynth': 'OnlySynth', 'OnlyReal': 'OnlyReal',
                 }
method2marker = {'GESPI': 'o', 'OnlySynth': 'D', 'OnlyReal': '^'}
hue_order = ['OnlyReal', 'OnlySynth', 'GESPI']


def desc4paper(x):
    if x in desc4paper_dict.keys():
        return desc4paper_dict[x]
    else:
        return x


def plot(results, save_path, x=None, hue='Method', y='Coverage',
                     alpha=0.1, epsilon=0.05, showmeans=True, methods2plot=None,):
    if x != 'Method' and hue != 'Method':
        print(f"Warning: Both 'x' ({x}) and 'hue' ({hue}) are not set to 'Method'.")
    font_size = 22
    font_size_ticks = 17
    results = results.copy().reset_index()
    if methods2plot is None:
        methods2plot = set(results['Method'].values)
    if x is None or x == hue:
        results = results[[hue, y]]
    elif hue is None:
        results = results[[x, y]]
    else:
        results = results[[x, hue, y]]
    results_ = results.loc[results['Method'].isin(methods2plot)]
    results_ = results_.replace([np.inf, -np.inf], np.nan)
    results_ = results_.dropna(inplace=False)
    if results_.empty:
        print('Results are empty after dropping None and inf values --- skipping plot generation...')
        return
    fig = plt.figure(figsize=([4, 5]))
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
        if hue is None:
            hue_levels = [1]
        if x is None:
            category_levels = [1]
        else:
            category_levels = list(results_[x].unique())
        offsets = np.linspace(-0.19, 0.19, len(hue_levels))  # Adjust for dodge
        if len(hue_levels) <= 3:
            offsets = np.linspace(-0.17, 0.17, len(hue_levels))  # Adjust for dodge
        if hue is None or len(results_[hue].unique()) == 1:
            offsets = [0,] * len(hue_levels)
        for i, category in enumerate(category_levels):
            for j, hue_ in enumerate(hue_levels):
                if x is None:
                    subset = results_[(results_[hue] == hue_)]
                if hue is None:
                    subset = results_[(results_[x] == category)]
                    hue_ = category
                else:
                    subset = results_[(results_[x] == category) & (results_[hue] == hue_)]
                if not subset.empty:
                    mean_value = subset[y].mean()  # Compute mean
                    x_position = i + offsets[j]  # Adjust x position for dodge
                    ax.scatter(x_position, mean_value, color=curr_palette[hue_], edgecolor='black', s=100, zorder=3, marker=method2marker[hue_])
    if y == 'Type-I-Error':
        ax.axhline(alpha, linestyle='dashed', color='black', label=r'$\alpha$')
        ax.axhline(alpha+epsilon, linestyle='dashed', color='gray', label=r'$\alpha + \varepsilon$')
    plt.tick_params(axis='both', which='major', labelsize=font_size_ticks)
    ax.set_xlabel(desc4paper(x), fontsize=font_size)
    ax.set_ylabel(desc4paper(y), fontsize=font_size)
    if x == 'Method':
        xticks = ax.get_xticks()
        xlabels = [tick.get_text() for tick in ax.get_xticklabels()]
        xlabels = [method2legend[x] if x in method2legend else x for x in xlabels]
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels)
        ax.tick_params(axis='x', rotation=45)
    if x == 'model1_vs_model2':
        xticks = ax.get_xticks()
        xlabels = [tick.get_text() for tick in ax.get_xticklabels()]
        xlabels = [x.replace(' vs. ', '\nvs.\n') for x in xlabels]
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels)
        ax.tick_params(axis='x', rotation=90)
    fig.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    labels = [method2legend[x] if x in method2legend.keys() else x for x in labels]
    plt.legend(handles, labels, loc='center left', bbox_to_anchor=(1.04, 0.5), fontsize=font_size)
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(save_path + '/' + y + '.pdf', bbox_inches='tight')
    ax.get_legend().remove()
    plt.savefig(save_path + '/' + y + '_no_legend.pdf', bbox_inches='tight')


def filter_and_plot(save_path, results, x='Method', methods2plot=None, alpha=0.1, epsilon=0.05, **kwargs):
    curr_results = results.copy()
    if curr_results.empty:
        print('Results are empty... exit')
        exit(1)
    for k, v in kwargs.items():
        if isinstance(v, list):
            curr_results = curr_results[curr_results[k].astype(str).isin(v)]
        else:
            curr_results = curr_results[curr_results[k].astype(str) == str(v)]
    if x != 'alpha':
        curr_results = curr_results[curr_results['alpha'].astype(str) == str(alpha)]
    curr_results = curr_results[curr_results['epsilon'].astype(float).astype(str) == str(float(epsilon))]
    if curr_results.empty:
        print('Results are empty after filtering... exit')
        exit(1)

    os.makedirs(save_path, exist_ok=True)
    plot(results=curr_results, save_path=save_path, hue='Method', x=x, y='Power',
                     alpha=alpha, epsilon=epsilon, showmeans=True, methods2plot=['OnlyReal', 'OnlySynth', 'GESPI'])
    plt.close()
    plot(results=curr_results, save_path=save_path, hue='Method', x=x, y='Type-I-Error',
                     alpha=alpha, epsilon=epsilon, showmeans=True, methods2plot=['OnlyReal', 'OnlySynth', 'GESPI'])
    plt.close()


def load_results(results_dir):
    results = pd.DataFrame({})
    for results_dir_ in results_dir:
        files = glob.glob(os.path.join(results_dir_, 'results/results.pkl'))
        for f in files:
            curr_results = pd.read_pickle(f)
            results = pd.concat([results, curr_results], ignore_index=True)
    return results


def load_and_plot(save_path, results_dir, x='Method', methods2plot=None, alpha=0.05, epsilon=0.02, **kwargs):
    results = load_results(results_dir)
    return filter_and_plot(save_path, results, x, methods2plot=methods2plot, alpha=alpha, epsilon=epsilon, **kwargs)
