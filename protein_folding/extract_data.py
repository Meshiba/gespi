from pathlib import Path
import time
import json
import os
import argparse
from utils_data import extract_protein_info, extract_msa_info


def main(save_path: str, data_dir: str, msa: bool, real_structure_dir: str=None):
    save_path = Path(save_path)
    data_dir = Path(data_dir)
    if real_structure_dir is not None:
        real_structure_dir = Path(real_structure_dir)
    proteins = {}
    success = 0

    s_time = time.time()
    for protein_folder in data_dir.glob("*"):
        if not protein_folder.is_dir():
            continue
        protein_name = protein_folder.name
        if msa:
            protein_msa_info = extract_msa_info(data_dir / protein_name)
            protein_info = {protein_name: protein_msa_info}
        else:
            protein_name = protein_name.split('_')[0]
            protein_info = extract_protein_info(data_dir, protein_name, real_structure_dir=real_structure_dir)
            if protein_info == -1:
                continue
        proteins.update(protein_info)
        success += 1

    e_time = time.time()
    print(f'Total time to extract information = {e_time - s_time} seconds')
    print(f'Successfully save {success} proteins')

    # save extracted data
    os.makedirs(save_path, exist_ok=True)
    with open(save_path / 'proteins.json', 'w') as f:
        json.dump(proteins, f)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_path", required=True, help="Path to save extracted data")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to input data folder")
    parser.add_argument("--real_structure_dir", type=str, default=None, help="Path to real structure data folder")
    parser.add_argument("--msa", action='store_true', help="Data is msa")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    main(args.save_path, args.data_dir, args.msa, args.real_structure_dir)

