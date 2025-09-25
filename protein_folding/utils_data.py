import os
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Tuple
import re
import glob
from Bio.PDB import PDBParser, MMCIFParser, Polypeptide
from Bio import pairwise2


def load_plddt_from_pdb(pdb_path: Path) -> np.ndarray:
    """Extracts pLDDT values from a predicted PDB file (saved in B-factor column)."""
    plddt = []
    residue_ids = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM"):
                res_id = int(line[22:26].strip())
                if res_id not in residue_ids:
                    plddt.append(float(line[60:66].strip()))
                    residue_ids.append(res_id)
    return np.array(plddt)


def load_pae_from_json(pae_json_path: Path, msa: bool=False) -> np.ndarray:
    with open(pae_json_path) as f:
        pae_data = json.load(f)
    if msa:
        return np.array(pae_data[0]['predicted_aligned_error'])
    return np.array(pae_data['predicted_aligned_error'])


def extract_protein_info(protein_dir: Path, protein_name: str, msa: bool=False, real_structure_dir: Path=None) -> Dict:
    pdb_path = protein_dir / f'{protein_name}_*rank_001_*.pdb' if not msa else protein_dir / f"{protein_name}.pdb"
    match_pdb = glob.glob(str(pdb_path))
    pae_path = protein_dir / f'{protein_name}_predicted_aligned_error_v1.json' if not msa else protein_dir / f"{protein_name}_pae.json"
    if not match_pdb or not pae_path.exists():
        print(f"Missing files in {protein_dir} for protein {protein_name}")
        return -1
    pdb_path = match_pdb[0]
    plddt = load_plddt_from_pdb(pdb_path)
    pae = load_pae_from_json(pae_path, msa=msa)
    protein_info = {protein_name: {'plddt': plddt.tolist(),
                                    'pae': pae.tolist(),
                                    }}
    # get predicted structure
    predicted_structure, seq = load_structure_and_seq_from_pdb(pdb_path)
    if real_structure_dir is not None:
        # load real structure and save predicted and real structures
        real_structure_path = real_structure_dir / f"{protein_name}.cif"
        if not os.path.exists(real_structure_path):
            print(f'Missing real structure file in {protein_dir} for protein {protein_name}')
            real_structure = None
            found, len_seq = 0, len(seq)
        else:
            real_structure, found, len_seq = load_structure_from_cif_and_align_to_seq(real_structure_path, seq)
        protein_info[protein_name]['predicted_structure'] = predicted_structure
        protein_info[protein_name]['real_structure'] = real_structure
        protein_info[protein_name]['n_found'] = found
        protein_info[protein_name]['len_seq'] = len_seq
    return protein_info


def parse_alignment_fasta(alignment_path: Path) -> Tuple[str, str]:
    """Parses alignment FASTA file with one aligned sequence. Returns (protein_id, aligned_sequence)."""
    with open(alignment_path) as f:
        lines = f.read().strip().split('\n')
    if len(lines) < 2:
        raise ValueError(f"Invalid FASTA format in {alignment_path}")
    prot_id = lines[0].lstrip('>')
    aligned_seq = lines[1].strip()
    return prot_id, aligned_seq


def load_sequence_fasta(seq_path: Path) -> str:
    """Parses a FASTA file containing the full protein sequence."""
    with open(seq_path) as f:
        lines = f.read().strip().split('\n')
    return ''.join(lines[1:]).replace(' ', '')


def find_alignment_segments(full_seq: str, aligned_seq: str) -> List[Tuple[int, int]]:
    """
    Finds start and end indices of each aligned segment within the full sequence.
    Ignores lowercase letters (insertions) and gaps ('-') in aligned_seq.
    """
    segments = []
    cursor = 0

    # Split aligned_seq into segments of consecutive uppercase letters (aligned residues)
    # Use regex to extract uppercase substrings skipping gaps and lowercase
    aligned_parts = re.findall(r'[A-Z]+', aligned_seq)

    for part in aligned_parts:
        match_index = full_seq.find(part, cursor)
        if match_index == -1:
            raise ValueError(f"Could not match aligned part '{part}' in full sequence after index {cursor}")
        segments.append((match_index, match_index + len(part) - 1))
        cursor = match_index + len(part)

    return segments


def extract_msa_info(msa_root: Path) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """
    Extracts pLDDT and PAE of MSA proteins.
    Returns dict: {main_protein_name: {msa_protein_id: {'plddt': ..., 'pae': ..., 'aligned_segments': ...}}}
    """
    msa_data = {}
    for protein_dir in msa_root.glob("*"):
        if not protein_dir.is_dir():
            continue
        protein_name = protein_dir.name

        alignment_path = protein_dir / "alignment.fasta"
        sequence_path = protein_dir / f'{protein_name}.fasta'

        if not alignment_path.exists() or not sequence_path.exists():
            continue

        try:
            _, aligned_seq = parse_alignment_fasta(alignment_path)
            full_seq = load_sequence_fasta(sequence_path)
            aligned_segments = find_alignment_segments(full_seq, aligned_seq)
        except Exception as e:
            print(f"Skipping {protein_dir.name} due to error: {e}")
            continue

        try:
            info = extract_protein_info(protein_dir, protein_name, msa=True)
            info[protein_name]['aligned_segments'] = aligned_segments
        except FileNotFoundError:
            continue

        msa_data.update(info)

    return msa_data


def load_structure_and_seq_from_pdb(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pred", pdb_path)
    model = structure[0]

    ppb = Polypeptide.PPBuilder()
    for chain in model:
        peptides = ppb.build_peptides(chain)
        if not peptides:
            continue
        sequence = str(peptides[0].get_sequence())
        coords = []
        for residue in peptides[0]:
            if 'CA' in residue:
                coords.append([float(x) for x in residue["CA"].coord])
            else:
                raise ValueError(f'There is no coordinate predicted for residue {residue.resname} in id {residue.id[1]}')
        return coords, sequence

    raise ValueError("No valid peptide found in PDB file.")


def load_structure_from_cif_and_align_to_seq_old(cif_path, sequence):
    protein_name = os.path.basename(cif_path)
    if os.path.getsize(cif_path) == 0:
        print(f'[INFO] file is empty for protein {protein_name} - {cif_path}.')
        return [], 0, len(sequence)
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("protein", cif_path)

    # Pick chain
    chain = next(structure.get_chains())

    # Get sequence from structure (SEQRES)
    ppb = Polypeptide.PPBuilder()
    chain_seq = ""
    for pp in ppb.build_peptides(chain):
        chain_seq += str(pp.get_sequence())

    # Align structure sequence to given sequence
    alignment = pairwise2.align.globalxx(sequence, chain_seq, one_alignment_only=True)[0]
    seq_aligned, struct_seq_aligned = alignment.seqA, alignment.seqB

    # Map coordinates
    coords = []
    struct_residues = [res for res in chain.get_residues() if Polypeptide.is_aa(res)]
    struct_idx = 0
    found_count = 0

    for seq_aa, struct_aa in zip(seq_aligned, struct_seq_aligned):
        if seq_aa == "-":  # gap in given sequence
            continue
        if struct_aa == "-":  # residue missing in structure
            coords.append(None)
        else:
            residue = struct_residues[struct_idx]
            struct_idx += 1
            if residue.has_id("CA"):
                coords.append([float(x) for x in residue["CA"].coord])
                found_count += 1
            else:
                coords.append(None)

    print(f"[INFO] {protein_name} Found coordinates for {found_count}/{len(sequence)} residues "
          f"({found_count/len(sequence)*100:.2f}%).")

    return coords, found_count, len(sequence)


def load_structure_from_cif_and_align_to_seq(cif_path, sequence):
    protein_name = os.path.basename(cif_path)
    if os.path.getsize(cif_path) == 0:
        print(f'[INFO] file is empty for protein {protein_name} - {cif_path}.')
        return [], 0, len(sequence)
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("protein", cif_path)

    # Pick the chain that best matches the provided sequence
    ppb = Polypeptide.PPBuilder()
    best_chain = None
    best_score = -1
    best_chain_seq = None

    for chain in structure.get_chains():
        chain_seq = "".join([str(pp.get_sequence()) for pp in ppb.build_peptides(chain)])
        if not chain_seq:
            continue
        score = pairwise2.align.globalxx(sequence, chain_seq, score_only=True)
        if score > best_score:
            best_score = score
            best_chain = chain
            best_chain_seq = chain_seq

    if best_chain is None:
        print(f"[ERROR] No valid chains found in {protein_name}")
        return [None] * len(sequence), 0, len(sequence)

    # Warn if there’s a poor match
    coverage = best_score / max(len(sequence), len(best_chain_seq))
    if coverage < 0.5:
        print(f"[WARNING] Low sequence coverage ({coverage:.2%}) for {protein_name}")

    # Align the best chain's sequence to the reference sequence
    alignment = pairwise2.align.globalxx(sequence, best_chain_seq, one_alignment_only=True)[0]
    seq_aligned, struct_seq_aligned = alignment.seqA, alignment.seqB

    # Map residues to coordinates
    coords = []
    struct_residues = [res for res in best_chain.get_residues() if Polypeptide.is_aa(res)]
    struct_idx = 0
    found_count = 0

    for seq_aa, struct_aa in zip(seq_aligned, struct_seq_aligned):
        if seq_aa == "-":  # gap in reference sequence → skip
            continue
        if struct_aa == "-":  # residue missing in structure
            coords.append(None)
        else:
            residue = struct_residues[struct_idx]
            struct_idx += 1
            if residue.has_id("CA"):
                coords.append([float(x) for x in residue["CA"].coord])
                found_count += 1
            else:
                coords.append(None)

    print(f"[INFO] {protein_name}: Found Cα coords for {found_count}/{len(sequence)} residues "
          f"({found_count / len(sequence) * 100:.2f}%). Best chain = {best_chain.id}")

    return coords, found_count, len(sequence)