import os
import argparse
import requests
from pathlib import Path
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
from Bio import SeqIO
from Bio.PDB import PDBParser, PPBuilder


ALPHAFOLD_BASE_URL = "https://alphafold.ebi.ac.uk/files"

def parse_a3m(a3m_path):
    with open(a3m_path, "r") as f:
        lines = f.read().splitlines()

    entries = []
    i = 0
    while i < len(lines):
        if lines[i].startswith(">"):
            header = lines[i][1:].split()[0]
            seq = lines[i+1]
            entries.append((header, seq))
            i += 2
        else:
            i += 1
    return entries

def download_alphafold_files(uniprot_id, target_dir):
    files = {
        f"{uniprot_id}.pdb": f"{ALPHAFOLD_BASE_URL}/AF-{uniprot_id}-F1-model_v4.pdb",
        f"{uniprot_id}_pae.json": f"{ALPHAFOLD_BASE_URL}/AF-{uniprot_id}-F1-predicted_aligned_error_v4.json",
    }

    os.makedirs(target_dir, exist_ok=True)
    downloaded = True

    for fname, url in files.items():
        out_path = os.path.join(target_dir, fname)
        if fname.endswith('.pdb'):
            pdb_path = out_path
        if not os.path.exists(out_path):
            response = requests.get(url)
            if response.status_code == 200:
                with open(out_path, "wb") as f:
                    f.write(response.content)
            else:
                downloaded = False
                break  # no structure found, skip this protein

    # extract the sequence from the pdb file
    if downloaded:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("model", pdb_path)
        model = structure[0]
        chain = next(model.get_chains())  # assuming one chain
        ppb = PPBuilder()
        peptides = ppb.build_peptides(chain)
        if len(peptides) == 0:
            downloaded = False
        seq = peptides[0].get_sequence()
        rec = SeqRecord(Seq(str(seq)), id=uniprot_id, description="AlphaFold PDB-derived sequence")
        fasta_path = os.path.join(target_dir, f'{uniprot_id}.fasta')
        SeqIO.write(rec, fasta_path, "fasta")

    return downloaded

def process_all(data_root, output_root):
    data_root = Path(data_root)
    output_root = Path(output_root)
    os.makedirs(output_root, exist_ok=True)

    downloaded_cache = {}  # uniprot_id -> path where downloaded
    global_log = {}

    for msa_dir in sorted(data_root.glob("*_env")):
        protein_name = msa_dir.name.replace("_env", "")
        a3m_file = msa_dir / "uniref.a3m"
        if not a3m_file.exists():
            continue

        entries = parse_a3m(a3m_file)
        result_protein_dir = output_root / protein_name
        os.makedirs(result_protein_dir, exist_ok=True)

        total = 0
        found = 0

        for header, seq in entries:
            if header.startswith("UniRef100_"):
                uniprot_id = header.replace("UniRef100_", "")
            else:
                continue  # skip unknown format

            total += 1
            target_dir = result_protein_dir / uniprot_id
            if uniprot_id in downloaded_cache:
                # create symlinks to existing files
                link_target = downloaded_cache[uniprot_id]
                os.makedirs(target_dir, exist_ok=True)
                for ext in [".pdb", "_pae.json"]:
                    fname = f"{uniprot_id}{ext}"
                    link_path = target_dir / fname
                    if not link_path.exists():
                        os.symlink(os.path.abspath(link_target / fname), link_path)
                # save alignment file
                with open(target_dir / "alignment.fasta", "w") as out_f:
                    out_f.write(f">{uniprot_id}\n{seq}\n")
                found += 1
            else:
                success = download_alphafold_files(uniprot_id, target_dir)
                if success:
                    downloaded_cache[uniprot_id] = target_dir
                    with open(target_dir / "alignment.fasta", "w") as out_f:
                        out_f.write(f">{uniprot_id}\n{seq}\n")
                    found += 1
                else:
                    # clean incomplete folder
                    if target_dir.exists():
                        for f in target_dir.glob("*"):
                            f.unlink()
                        target_dir.rmdir()

        global_log[protein_name] = {"total_msa_seqs": total, "found_in_alphafold": found}

        # save log per protein
        with open(result_protein_dir / "log.txt", "w") as f:
            f.write(f"Total MSA sequences: {total}\n")
            f.write(f"AlphaFold structures found: {found}\n")

    # save global summary log
    with open(output_root / "summary_log.txt", "w") as f:
        for pname, stats in global_log.items():
            f.write(f"{pname}: {stats['found_in_alphafold']}/{stats['total_msa_seqs']} structures found\n")

def main():
    parser = argparse.ArgumentParser(description="Download PDBs and save alignments from MSAs.")
    parser.add_argument("--data_dir", type=str, help="Path to the data folder containing '*_env' subfolders, which are created when running AlphaFold2 via ColabFold.")
    parser.add_argument("--results_dir", type=str, help="Path to the folder where results will be saved")
    args = parser.parse_args()

    process_all(args.data_dir, args.results_dir)

if __name__ == "__main__":
    main()

