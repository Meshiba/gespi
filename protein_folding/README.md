# Protein Folding Experiments

This folder contains the experiments for protein folding using **AlphaFold2** on CASP14 proteins, as presented in the paper.  
The workflow involves predicting protein structures, processing MSAs, extracting data, and running the main experiments.

---

## Environment Setup

The code requires the following Python packages (tested versions listed):

- `numpy`==1.26.4
- `pandas`==2.3.0
- `matplotlib`==3.10.3  
- `seaborn`==0.13.2  
- `tqdm`==4.67.1  
- `biopython`==1.79 
- `requests`==2.32.4  
- `pyyaml`==6.0.2  


---

## Pipeline Overview

The experiments are structured as a multi-step pipeline:

0. **Prepare AlphaFold2 predictions**
   * Run AlphaFold2 / ColabFold to predict structures for CASP14 proteins.
   * Save all predicted structures and associated data in the `data/casp14_alphafold_prediction/` folder.
   * [ColabFold link](https://colab.research.google.com/github/sokrypton/ColabFold/blob/main/ColabFold.ipynb)

    **Download real protein structures (CIF files)**
    * Download CIF files corresponding to CASP14 proteins from the PDB database or the CASP website.
    * Save the CIF files in `./data/casp14_real_structures/`
    * Each file should be named using the CASP14 protein name only, e.g., `T1078.cif`.
1. **Download the PDBs of MSAs** using `download_msa_pdb_files.py`.

2. **Extract data** using `extract_data.py`:

   * Once for CASP14 proteins (real structures)
   * Once for MSAs

3. **Run main experiments** using `main.py` with configuration files.
4. **Plot results** using `plot_main.py`.
---

## Step 1: Download MSAs and PDBs

```bash
python download_msa_pdb_files.py \
    --data_dir ./data/casp14_alphafold_prediction/ \
    --results_dir ./data/msa_data/
```

* `--data_dir`: Path to the folder containing `*_env` subfolders created by AlphaFold2 / ColabFold
* `--results_dir`: Path to save downloaded alignments and PDB files

---

## Step 2: Extract Data

Extract real protein structures:

```bash
python extract_data.py \
    --data_dir ./data/casp14_alphafold_prediction/ \
    --save_path ./data/protein_info/casp14/ \
    --real_structure_dir ./data/casp14_real_structures/
```

Extract MSAs:

```bash
python extract_data.py \
    --data_dir ./data/msa_data/ \
    --save_path ./data/protein_info/msas/ \
    --msa
```

* `--data_dir`: Path to input data folder
* `--save_path`: Path to save extracted data
* `--real_structure_dir`: Path to real protein structures (only needed for real CASP14 proteins)
* `--msa`: Flag to indicate extraction is for MSAs

---

## Step 3: Run Experiments

```bash
python main.py \
    -c ./experiments/config_files/exp.yml \
    -s ./results/ \
    key1=value1 key2=value2
```

* `-c` / `--config_path`: Path to a YAML configuration file (optional)
* `-s` / `--save_path`: Directory to save results
* `key=value` pairs: Optional overrides for parameters specified in the config file
- **Run distribution:**  
  - By default, experiments run sequentially.  
  - If you pass `distribute=True` in the command line, runs will be **distributed per seed**.  
  - The number of parallel processes is controlled with the additional argument `num_processes=...` (also passed in the command line).  
  - Example:  
    ```bash
    python main.py -c ./experiments/config_files/exp.yml -s ./results/ run_id=1 distribute=True num_processes=10
    ```
---

## Step 4: Plot Results
```bash
    python plot_main.py  \
    -p ./results/plots/alpha_0.05/  \
    -r ./results/dataset_CASP14_uniref_env_n_cal_10_n_cal_synt_1000_epsilon_0.05_alpha_0.05-0.1-0.15_n_seeds_10/ \
    --alpha 0.05 --epsilon 0.05
```
* `-p` / `--plot_dir`: Directory to save plots
* `-r` / `--results_dir`: Path to results folder(s) produced by the main experiments
* `--x`: Column for x-axis (optional)
* `--alpha` / `--epsilon`: Plotting parameters
* Optional additional key-value arguments can be provided to filter results

---

## Notes

* Ensure all AlphaFold2 predictions (including the MSA files) and CIF files of real structures are prepared before running extraction and main experiments.
* Results will be automatically saved in the folder specified by `--save_path`.
* Use configuration files to reproduce the exact experiments from the paper.
