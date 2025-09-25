from collections import defaultdict
import json
import os
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse
import sympy as sp
import torch
from huggingface_hub import login


def safe_verify(a, b):
    """Type-robust verify wrapper."""
    # Normalize matrices
    if isinstance(a, sp.MutableDenseMatrix):
        a = sp.ImmutableMatrix(a)
    if isinstance(b, sp.MutableDenseMatrix):
        b = sp.ImmutableMatrix(b)

    # Convert strings to sympy if possible
    if isinstance(a, str):
        try: a = sp.sympify(a)
        except Exception: pass
    if isinstance(b, str):
        try: b = sp.sympify(b)
        except Exception: pass

    try:
        return verify(a, b)
    except Exception:
        # fallback: strict equality
        return a == b
    

def parse_completion(completion, mode="first_match"):
    return parse(
        completion,
        extraction_config=[
            LatexExtractionConfig(
                normalization_config=NormalizationConfig(
                    nits=False,
                    malformed_operators=False,
                    basic_latex=True,
                    equations=True,
                    boxed="all",
                    units=True,
                ),
                # Ensures that boxed is tried first
                boxed_match_priority=0,
                try_extract_without_anchor=False,
            )
        ],
        extraction_mode=mode,
    )


def call_llm(prompt, tokenizer, model, max_tokens=32, temperature=0.0, device="cuda"):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=(temperature != 0.0),
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()


def llm_verify(prompt, solution, generated_answer, tokenizer, model, device="cuda", batch_id=None):
    """
    Ask the LLM to check if the generated_answer is equivalent to the known solution.
    """
    query = f"""
    You are given a math problem, a reference solution, and a generated answer. 
    Determine if the generated answer is equivalent to the solution. 
    Answer "Yes" or "No".

    Problem:
    {prompt}

    Reference Solution:
    {solution}

    Generated Answer:
    {generated_answer}

    Are they equivalent? Answer Yes or No:
    """
    print('Using llm_verify', flush=True)
    response = call_llm(query, tokenizer, model, device=device)
    print(f'batch_id={batch_id}, solution={solution}, res={generated_answer}, correct? {response}', flush=True)
    return 1 if "yes" in response.lower() else 0


def collect_and_save_results(data_path, output_file, model_name = "deepseek-ai/deepseek-math-7b-instruct"):
    """
    Collect completions for a model/dataset, parse them, compute majority vote & correctness,
    and save results in the desired JSON format.
    """
    files = sorted(os.listdir(data_path))
    formatted_results = []

    # load llm for verefication and extraction of answers if needed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    model.eval()

    for file in files:
        if not file.startswith("batch_") or not file.endswith(".json"):
            continue
        
        # extract batch id from file name
        batch_id = int(file.replace("batch_", "").replace(".json", ""))

        with open(os.path.join(data_path, file)) as f:
            results = json.load(f)  # list of results for this batch

        for res in results:
            if isinstance(res["solution"], list) and len(res["solution"]) == 1:
                res["solution"] = res["solution"][0]
            solution = parse_completion(res["solution"])
            solution = solution[0] if len(solution) > 0 else res["solution"]
            answers_count = defaultdict(int)

            for comp in res["completions"]:
                if comp.get("finish_reason") != "stop":
                    continue
                answer_parsed = parse_completion(comp["text"])
                if len(answer_parsed) > 0:
                    answer = answer_parsed[0]
                    found = False
                    for a in answers_count:
                        if verify(a, answer):
                            answers_count[a] += 1
                            found = True
                            break
                    if not found:
                        answers_count[answer] += 1

            # decide majority vote and correctness
            if len(answers_count) == 0:
                majority_vote = None
                is_correct = -1  # no finished answers
            else:
                majority_vote = max(answers_count, key=answers_count.get)
                try:
                    is_correct = 1 if (len(solution) > 0 and safe_verify(majority_vote, solution)) else 0
                    if is_correct == 0:  # try to verify with LLM
                        is_correct = llm_verify(res['prompt'], solution, majority_vote, tokenizer, model, device, batch_id)
                except Exception:
                    is_correct = -1

            formatted_results.append({
                "batch_id": batch_id,
                "prompt": res["prompt"],
                "is_correct": is_correct,
                "majority_vote": str(majority_vote) if majority_vote is not None else None,
                "solution": str(solution),
            })

    # save results
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(formatted_results, f, indent=2)


def main(data_path, output_file):
    collect_and_save_results(data_path, output_file)


def get_args():
    parser = argparse.ArgumentParser(description="Run experiments.")
    parser.add_argument("-d", "--data_path", required=True, help="Path to generated answers.")
    parser.add_argument("-s", "--output_file", required=True, help="Path to save results.")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    main(args.data_path, args.output_file)
