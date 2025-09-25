# Hypothesis Testing for Win Rate of Large Reasoning Models

This folder contains the code for the *hypothesis testing experiments on the win rate of large reasoning models* presented in the paper.  

The workflow is divided into four main scripts:  

1. **`generate_answers.py`** – Run the models on a dataset and save the generated answers.  
2. **`process_answers.py`** – Process the generated answers to determine correctness and save the results.  
3. **`eval_models.py`** – Run the hypothesis testing methods on the processed results.  
4. **`plot_main.py`** – Create plots from the evaluation results.  

---

## Requirements

Install the dependencies using the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
```
---

## Usage Examples

### 1. **Generate answers**
```bash
python generate_answers.py \
    -m model_name \
    -d dataset_name \
    -s data/results/{model_name}/{dataset_name}/generated_answers.json \
    -t 0.6
```
- `-m` / `--model`: Model name
- `-d` / `--dataset`: Dataset name
- `-s` / `--save_path`: Path to save generated answers
- `-t` / `--temp`: Temperature parameter (default 0.6)

### 2. **Process answers**
```bash
python process_answers.py \
    -d data/results/{model_name}/{dataset_name}/generated_answers.json \
    -s data/processed_results/{model_name}/{dataset_name}.json
```
- `-d` / `--data_path`: Path to generated answers
- `-s` / `--output_file`: Path to save processed results

### 3. **Evaluate models**
```bash
python eval_models.py \
    --model1_path data/processed_results/{model_1}/{dataset_real}.json \
    --model1_path_synt data/processed_results/{model_1}/{dataset_synt}.json \
    --model1_name {model_1} \
    --model2_path data/processed_results/{model_2}/{dataset_real}.json \
    --model2_path_synt data/processed_results/{model_2}/{dataset_synt}.json \
    --model2_name {model_2} \
    --dataset_name dataset_real \
    --dataset_synt_name dataset_synt \
    --save_path results/eval/ \
    --n_trials 50 \
    --n_outer_runs 50 \
    --sample_fraction 0.5 \
    --n_synt 500 \
    --alpha 0.05 \
    --epsilon 0.02
```
- Supports optional `--config_path` to load a config file instead of specifying all arguments.
- `--save_path`: Directory to save evaluation results and plots.
- **Note:** A run-specific subdirectory is automatically created inside `results/eval/`. You will need to specify this specific folder when using `plot_main.py`.
- See `run_comparisons.sh` for an example bash script that runs the evaluation presented in the paper after the results are processed and saved in `./data/processed_results/` (executes via SLURM using `sbatch`).

### 4. **Plot results**
```bash
python plot_main.py \
    -r results/eval/{run_folder1} results/eval/{run_folder2} \
    -p results/plots/ \
    --x model1_vs_model2 \
    --epsilon 0.02 \
    --alpha 0.05
```
- `-r` / `--results_dir`: One or more **paths to directories** containing evaluation results. You must specify the path to the folder that contains the `results/` subdirectory (created by `eval_models.py`). If you want to plot several runs in a single figure, you can provide multiple such paths separated by spaces.

For example, by running the bash script run_somparisons.sh, running the plot with the following value for -r arg: results/deepseek-ai_DeepSeek-R1-Distill-Qwen-1_5B_vs_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_temp_0.0_real_aime25_synt_olympiadbench/frac_0.5_n_synt_100_q_0.05_e_0.02_n_trials_50_n_outer_50/ results/Qwen_Qwen3-1_7B_temp_0.0_vs_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_temp_0.0_real_aime25_synt_olympiadbench/frac_0.5_n_synt_100_q_0.05_e_0.02_n_trials_50_n_outer_50/
- `-p` / `--plot_dir`: Directory to save plots
- `--x`: Name of the x-axis column (default Method)
- `--epsilon` / `--alpha`: Parameters for plotting metrics
- Optional additional filters: `key=value`
- Replace `{run_folder1}`,`{run_folder2}` with the actual run-specific folder created by `eval_models.py`.
**Example usage:**
If you run the bash script `run_comparisons.sh`, you can plot results using:
```bash
-r results/deepseek-ai_DeepSeek-R1-Distill-Qwen-1_5B_vs_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_temp_0.0_real_aime25_synt_olympiadbench/frac_0.5_n_synt_100_q_0.05_e_0.02_n_trials_50_n_outer_50/ \
  results/Qwen_Qwen3-1_7B_temp_0.0_vs_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_temp_0.0_real_aime25_synt_olympiadbench/frac_0.5_n_synt_100_q_0.05_e_0.02_n_trials_50_n_outer_50/

```
---

### Notes
- Run the scripts in order: `generate_answers.py` → `process_answers.py` → `eval_models.py` → `plot_main.py`.
- All intermediate results and plots are saved automatically.
