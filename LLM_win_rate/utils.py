import numpy as np
import random
import torch
import yaml
from argparse import Namespace


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_run_description(model1_name, model2_name, dataset_name, alpha, dataset_synt_name, epsilon, n_trials, n_outer_runs, sample_fraction, n_synt, **kwargs):
    name = f'{model1_name}_vs_{model2_name}_real_{dataset_name}_synt_{dataset_synt_name}/frac_{sample_fraction}_n_synt_{n_synt}_q_{alpha}_e_{epsilon}_n_trials_{n_trials}_n_outer_{n_outer_runs}'
    return name


def load_config(yaml_path: str) -> Namespace:
    """
    Load a YAML file and convert it into an argparse.Namespace.
    """
    with open(yaml_path, "r") as f:
        config_dict = yaml.safe_load(f)

    # Convert dict to Namespace
    return Namespace(**config_dict)

def get_model_desc(model_name):
    model_desc = {
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B": 'DS-7B',
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-1_5B": 'DS-1.5B',
    "Qwen_Qwen3-1_7B": 'Qwen3-1.7B',
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_temp_0.0": 'DS-7B (T=0)',
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-1_5B_temp_0.0": 'DS-1.5B (T=0)',
    "Qwen_Qwen3-1_7B_temp_0.0": 'Qwen3-1.7B (T=0)',
    }
    if model_name in model_desc.keys():
        return model_desc[model_name]
    return model_name
