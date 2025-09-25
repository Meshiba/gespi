from functools import partial
from vllm import LLM, SamplingParams
from datasets import load_dataset
from transformers import AutoTokenizer
import json
from tqdm import tqdm
import re
import os
import argparse
from utils import set_seed
SYSTEM_PROMPT = r"""You are a helpful AI Assistant. First, think through the reasoning inside <think>...</think>. Then, always present the final answer in \boxed{}."""


DATASETS = {
    "gsm8k": {
        "path": "madrylab/gsm8k-platinum",
        "name": "main",
        "split": "test",
        "question_column": "question",
        "solution_column": "answer",
    },
    "math500": {
        "path": "simplescaling/openaimath",
        "name": "",
        "split": "test",
        "question_column": "problem",
        "solution_column": "solution",
    },
    "aime25": {
        "path": "math-ai/aime25",
        "name": "",
        "split": "test",
        "question_column": "problem",
        "solution_column": "answer",
    },
    "olympiadbench": {
        "path": "Hothan/OlympiadBench",
        "name": "OE_TO_maths_en_COMP",
        "split": "train",
        "question_column": "question",
        "solution_column": "final_answer",
    },
}


def make_conversation(tokenizer, question_column, solution_column, example):
    conversation = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example[question_column]},
    ]
    prompt = tokenizer.apply_chat_template(
        conversation,
        continue_final_message=False,
        tokenize=False,
        add_generation_prompt=True,
    )
    return {"prompt": prompt, "solution": example[solution_column]}


def request_output_to_dict(request_output, solution):
    return {
        "prompt": request_output.prompt,
        "prompt_token_ids": request_output.prompt_token_ids,
        "solution": solution,
        "completions": [
            {
                "text": completion.text,
                "token_ids": completion.token_ids,
                "finish_reason": completion.finish_reason,
                "stop_reason": completion.stop_reason,
            }
            for completion in request_output.outputs
        ],
    }


def remove_ids_from_results(results):
    for result in results:
        result.pop("prompt_token_ids", None)
        for completion in result["completions"]:
            completion.pop("token_ids", None)
    return results


def load_model(model_name):
    llm = LLM(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return llm, tokenizer


def fetch_dataset(dataset_key, tokenizer):
    data_params = DATASETS[dataset_key]
    dataset = load_dataset(
        data_params["path"], data_params["name"], split=data_params["split"]
    )
    dataset = dataset.map(
        partial(
            make_conversation,
            tokenizer,
            data_params["question_column"],
            data_params["solution_column"],
        )
    )
    return dataset


def to_dir_name(name: str, temp: str=None) -> str:
    name = name.replace("/", "_").replace(".", "_")
    name = re.sub(r"[^\w\-]", "_", name)  # replace others with _
    if temp is not None and temp != 0.6:
        name += '_temp_' + str(temp)
    return name


def generate_answers(llm, dataset, res_folder, res_folder_no_ids, seed=42, temp=0.6):
    ## fix the seed
    set_seed(seed)
    max_tokens = 32_728
    if temp > 0:
        sampling_params = SamplingParams(
            n=64, temperature=temp, max_tokens=max_tokens, top_p=0.95, top_k=20, min_p=0
        )
    else:
        sampling_params = SamplingParams(
            n=1, temperature=0, max_tokens=max_tokens
        )

    batch_size = 1

    for i in tqdm(range(0, len(dataset), batch_size)):
        batch = dataset[i : i + batch_size]
        prompts = [prompt for prompt in batch["prompt"]]
        solutions = [solution for solution in batch["solution"]]
        print("generating batch", i, "of size", len(prompts))
        o = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=True)
        results = [
            request_output_to_dict(request_output, solution)
            for (request_output, solution) in zip(o, solutions)
        ]

        with open(f"{res_folder}/batch_{i}.json", "w") as f:
            json.dump(results, f, indent=2)

        results_no_ids = remove_ids_from_results(results)
        with open(f"{res_folder_no_ids}/batch_{i}.json", "w") as f:
            json.dump(results_no_ids, f, indent=2)


def main(model_name, dataset_name, save_path, temp=0.6):
    res_folder = save_path + f"results/{to_dir_name(model_name, temp=temp)}/{to_dir_name(dataset_name)}"
    os.makedirs(res_folder, exist_ok=True)
    res_folder_no_ids = save_path + f"results_no_ids/{to_dir_name(model_name, temp=temp)}/{to_dir_name(dataset_name)}"
    os.makedirs(res_folder_no_ids, exist_ok=True)
    llm, tokenizer = load_model(model_name)
    dataset = fetch_dataset(dataset_name, tokenizer)
    print(f"Loaded model: {model_name}, dataset: {dataset}")
    generate_answers(llm, dataset, res_folder, res_folder_no_ids, temp=temp)


def get_args():
    parser = argparse.ArgumentParser(description="Run experiments.")
    parser.add_argument("-m", "--model", required=True, help="Model name.")
    parser.add_argument("-d", "--dataset", required=True, help="Dataset name.")
    parser.add_argument("-s", "--save_path", required=True, help="Path to save results.")
    parser.add_argument("-t", "--temp", type=float, default=0.6, help="Temperture parameter.")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    main(args.model, args.dataset, args.save_path, temp=args.temp)

