import csv
import json
import math
import os
import random
import shutil
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import hydra
import numpy as np
from Bio.PDB import PDBIO, PDBParser
from Bio.PDB.Polypeptide import is_aa
from omegaconf import DictConfig, OmegaConf


AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


@dataclass
class CandidateMetrics:
    selection_score: float = 0.0
    quality_score: float = 0.0
    gate_passed: bool = False
    gate_failures: str = ""
    ptm: float = 0.0
    iptm: float = 0.0
    target_plddt: float = 0.0
    ipsae: float = 0.0
    ipsae_target_to_binder: float = 0.0
    ipsae_binder_to_target: float = 0.0
    ipsae_robust: float = 0.0
    ipsae_robust_target_to_binder: float = 0.0
    ipsae_robust_binder_to_target: float = 0.0
    ipsae_d0chn: float = 0.0
    ipsae_d0dom: float = 0.0
    iptm_d0chn: float = 0.0
    pdockq: float = 0.0
    pdockq2: float = 0.0
    lis: float = 0.0
    n0res: int = 0
    n0chn: int = 0
    n0dom: int = 0
    d0res: float = 0.0
    d0chn: float = 0.0
    d0dom: float = 0.0
    nres_target: int = 0
    nres_binder: int = 0
    dist_target: int = 0
    dist_binder: int = 0
    interface_contacts: int = 0
    pae_available: bool = False
    pdb_path: str = ""
    json_path: str = ""
    pae_path: str = ""


@dataclass
class Candidate:
    candidate_id: str
    target_seq: str
    binder_seq: str
    pdb_path: str
    metrics: CandidateMetrics
    cycle: int = -1


class InduceFlow:
    def __init__(self, args):
        self.args = args
        self._validate_binder_length_config()
        self.work_dir = self._prepare_work_dir(Path(args.output_dir))
        self.log_file = self.work_dir / "induceflow.log"
        self.metrics_csv = self.work_dir / "iteration_metrics.csv"
        self.summary_json = self.work_dir / "final_candidates.json"
        self._write_resolved_config()
        self._init_csv()
        self._check_external_tools()

    def run(self):
        self.log("Starting InduceFlow closed-loop design.")
        target_pdb = self.work_dir / "target_peptide_A.pdb"
        self.write_target_peptide_pdb(
            sequence=self.args.target_seq,
            ss_tendency=self.args.ss_tendency,
            out_pdb=target_pdb,
        )

        initial_complexes = self.generate_initial_complexes(target_pdb)
        if not initial_complexes:
            raise RuntimeError("ChordFlow did not produce any initial complex PDB files.")

        final_candidates = []
        for idx, init_pdb in enumerate(initial_complexes[: self.args.max_initial_candidates]):
            initial_id = f"init_{idx:03d}"
            self.log(f"Optimizing {initial_id}: {init_pdb}")
            best_candidate = self.optimize_candidate(initial_id, init_pdb)
            if best_candidate:
                final_candidates.append(best_candidate)

        final_candidates.sort(key=lambda item: item.metrics.selection_score, reverse=True)
        self._write_summary(final_candidates)
        self.log(f"Finished. Final candidates: {len(final_candidates)}")
        return final_candidates

    def write_target_peptide_pdb(self, sequence: str, ss_tendency: str, out_pdb: Path):
        sequence = self._normalize_sequence(sequence)
        ss = self._normalize_secondary_structure(ss_tendency, len(sequence))

        if self._try_write_with_peptidebuilder(sequence, ss, out_pdb):
            self.log(f"Target peptide built with PeptideBuilder: {out_pdb}")
            return

        self._write_backbone_pdb(sequence, ss, out_pdb)
        self.log(f"Target peptide built with internal backbone builder: {out_pdb}")

    def generate_initial_complexes(self, target_pdb: Path):
        out_dir = self.work_dir / "01_initial_complexes"
        out_dir.mkdir(parents=True, exist_ok=True)

        if self._uses_binder_length_range():
            binder_lengths = []
            for sample_idx in range(self.args.initial_samples):
                seed = self._make_seed()
                binder_len = self._sample_binder_length(seed)
                binder_lengths.append(binder_len)
                sample_dir = out_dir / f"sample_{sample_idx:03d}_len_{binder_len}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                cmd = self._chordflow_cmd(
                    task="binder_design",
                    pdb_path=target_pdb,
                    save_dir=sample_dir,
                    num_designs=1,
                    seed=seed,
                    extra_overrides=[f"binder_len={binder_len}"],
                )
                self._run_command(
                    cmd,
                    f"chordflow_initial_generation_{sample_idx:03d}_len_{binder_len}",
                    cwd=self.args.cwd,
                )
            self.log(f"Initial binder lengths sampled: {binder_lengths}")
        else:
            seed = self._make_seed()
            cmd = self._chordflow_cmd(
                task="binder_design",
                pdb_path=target_pdb,
                save_dir=out_dir,
                num_designs=self.args.initial_samples,
                seed=seed,
                extra_overrides=[f"binder_len={self.args.binder_len}"],
            )
            self._run_command(cmd, "chordflow_initial_generation", cwd=self.args.cwd)

        pdbs = self._find_pdbs(out_dir, exclude_names={"target.pdb", target_pdb.name})
        self.log(f"Initial complex count: {len(pdbs)}")
        return pdbs

    def optimize_candidate(self, initial_id: str, initial_pdb: Path):
        target_seq = self.args.target_seq
        curr_template = Path(initial_pdb)
        global_best: Optional[Candidate] = None
        accepted_for_exploration: Optional[Candidate] = None

        for cycle in range(self.args.max_cycles):
            cycle_dir = self.work_dir / "02_optimization" / initial_id / f"cycle_{cycle:02d}"
            inverse_dir = cycle_dir / "inverse_design"
            boltz_in_dir = cycle_dir / "boltz_inputs"
            boltz_out_dir = cycle_dir / "boltz_outputs"
            inverse_dir.mkdir(parents=True, exist_ok=True)
            boltz_in_dir.mkdir(parents=True, exist_ok=True)
            boltz_out_dir.mkdir(parents=True, exist_ok=True)

            seqs = self.run_sequence_recovery(curr_template, inverse_dir)
            if not seqs:
                self.log(f"{initial_id} cycle {cycle}: no recovered sequences.")
                break

            self.write_boltz_inputs(seqs, target_seq, boltz_in_dir)
            self.run_boltz_predict(boltz_in_dir, boltz_out_dir)
            cycle_candidates = self.collect_boltz_candidates(
                prediction_root=boltz_out_dir,
                seqs=seqs,
                initial_id=initial_id,
                cycle=cycle,
            )
            if not cycle_candidates:
                self.log(f"{initial_id} cycle {cycle}: no valid Boltz predictions.")
                break

            cycle_candidates.sort(key=lambda item: item.metrics.selection_score, reverse=True)
            cycle_best = cycle_candidates[0]
            self._record_cycle_candidates(initial_id, cycle, cycle_candidates)

            self.log(
                f"{initial_id} cycle {cycle}: best={cycle_best.metrics.selection_score:.4f} "
                f"(quality={cycle_best.metrics.quality_score:.4f}, "
                f"gate={'PASS' if cycle_best.metrics.gate_passed else 'FAIL'}, "
                f"ipSAE_min={cycle_best.metrics.ipsae:.4f}, "
                f"ipSAE_AtoB={cycle_best.metrics.ipsae_target_to_binder:.4f}, "
                f"ipSAE_BtoA={cycle_best.metrics.ipsae_binder_to_target:.4f}, "
                f"ipSAE_robust_min={cycle_best.metrics.ipsae_robust:.4f}, "
                f"pDockQ2={cycle_best.metrics.pdockq2:.4f}, "
                f"pTM={cycle_best.metrics.ptm:.4f}, ipTM={cycle_best.metrics.iptm:.4f}, "
                f"LIS={cycle_best.metrics.lis:.4f}, ipTM_d0chn={cycle_best.metrics.iptm_d0chn:.4f}, "
                f"A-pLDDT={cycle_best.metrics.target_plddt:.4f})"
            )

            if self._is_success(cycle_best.metrics):
                self._copy_final(initial_id, cycle_best, "FINAL")
                return cycle_best

            if global_best is None:
                global_best = cycle_best
                curr_template = Path(cycle_best.pdb_path)
                continue

            score_delta = cycle_best.metrics.selection_score - global_best.metrics.selection_score
            if score_delta > self.args.min_improvement:
                global_best = cycle_best
                curr_template = Path(cycle_best.pdb_path)
                self.log(f"{initial_id} cycle {cycle}: accepted as new global best.")
            elif score_delta >= -self.args.rollback_tolerance:
                accepted_for_exploration = cycle_best
                curr_template = Path(cycle_best.pdb_path)
                self.log(f"{initial_id} cycle {cycle}: accepted within rollback tolerance.")
            else:
                curr_template = Path(global_best.pdb_path)
                self.log(f"{initial_id} cycle {cycle}: rolled back to global best.")

        best = global_best or accepted_for_exploration
        if best:
            self._copy_final(initial_id, best, "BEST")
        return best

    def run_sequence_recovery(self, template_pdb: Path, out_dir: Path):
        seed = self._make_seed()
        cmd = self._chordflow_cmd(
            task="inverse_design",
            pdb_path=template_pdb,
            save_dir=out_dir,
            num_designs=self.args.seqs_per_cycle,
            seed=seed,
            extra_overrides=[f"flowmatcher.temp={self.args.sequence_temperature}"],
        )
        self._run_command(cmd, "chordflow_sequence_recovery", cwd=self.args.cwd)
        seqs = []
        for fasta in sorted(out_dir.rglob("*.fa*")):
            seqs.extend(self._read_fasta_sequences(fasta))

        unique = []
        seen = set()
        for seq in seqs:
            try:
                seq = self._normalize_sequence(seq)
            except ValueError:
                continue
            if seq and seq not in seen:
                seen.add(seq)
                unique.append(seq)
        return unique[: self.args.seqs_per_cycle]

    def write_boltz_inputs(self, binder_sequences, target_sequence, out_dir: Path):
        for idx, binder_seq in enumerate(binder_sequences):
            yaml_path = out_dir / f"seq_{idx:03d}.yaml"
            yaml_path.write_text(
                "\n".join(
                    [
                        "version: 1",
                        "sequences:",
                        "  - protein:",
                        "      id: A",
                        f"      sequence: {target_sequence}",
                        "      msa: empty",
                        "  - protein:",
                        "      id: B",
                        f"      sequence: {binder_seq}",
                        "      msa: empty",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

    def run_boltz_predict(self, input_dir: Path, output_dir: Path):
        extra_args = shlex.split(self.args.boltz_extra_args or "")
        cmd = [
            self.args.boltz_exec,
            "predict",
            str(input_dir),
            "--out_dir",
            str(output_dir),
            "--output_format",
            "pdb",
            "--override",
            "--write_full_pae",
        ]
        if not any(arg == "--seed" or arg.startswith("--seed=") for arg in extra_args):
            cmd.extend(["--seed", str(self._make_seed())])
        cmd.extend(extra_args)
        self._run_command(cmd, "boltz_predict", cwd=self.args.cwd)

    def collect_boltz_candidates(self, prediction_root: Path, seqs, initial_id: str, cycle: int):
        candidates = []
        prediction_dirs = self._find_prediction_dirs(prediction_root)
        for pred_dir in prediction_dirs:
            seq_idx = self._extract_seq_index(pred_dir)
            if seq_idx is None or seq_idx >= len(seqs):
                raise ValueError(f"Cannot map prediction directory to an input sequence: {pred_dir}")

            for json_path in sorted(pred_dir.glob("confidence_*.json")):
                stem = json_path.stem.removeprefix("confidence_")
                pdb_path = next((pred_dir / f"{stem}{suffix}" for suffix in (".pdb", ".cif")
                                 if (pred_dir / f"{stem}{suffix}").exists()), None)
                if pdb_path is None:
                    raise FileNotFoundError(f"Missing structure paired with {json_path.name}")
                pae_path = pred_dir / f"pae_{stem}.npz"
                metrics = self.parse_prediction_metrics(json_path, pdb_path, pae_path)
                candidates.append(
                    Candidate(
                        candidate_id=f"{initial_id}_c{cycle:02d}_{stem}",
                        target_seq=self.args.target_seq,
                        binder_seq=seqs[seq_idx],
                        pdb_path=str(pdb_path),
                        metrics=metrics,
                        cycle=cycle,
                    )
                )
        return candidates

    def parse_prediction_metrics(self, json_path: Path, pdb_path: Path, pae_path: Optional[Path] = None):
        data = self._load_json(json_path)
        ptm = self._as_unit_score(self._first_number(data, ["ptm", "pTM", "complex_ptm"]))
        iptm = self._as_unit_score(self._first_number(data, ["iptm", "ipTM", "complex_iptm"]))
        for pair_key in ["pair_chains_iptm", "pair_chains_ipTM"]:
            pair_iptm = self._extract_pair_metric(data, pair_key, "A", "B")
            if pair_iptm is not None:
                iptm = self._as_unit_score(pair_iptm)
                break

        target_plddt = self._extract_chain_plddt(data, chain_id="A")
        if target_plddt is None:
            target_plddt = self._mean_chain_plddt_from_pdb(pdb_path, chain_id="A")
        target_plddt = self._as_unit_score(target_plddt)

        ipsae_metrics = self.compute_ipsae(
            structure_path=pdb_path,
            pae_path=pae_path,
            pae=self._extract_pae(data),
            target_chain=self.args.target_chain,
            binder_chain=self.args.binder_chain,
        )

        score_values = {
            "ptm": ptm,
            "iptm": iptm,
            "ipsae": ipsae_metrics["ipsae"],
            "target_plddt": target_plddt,
        }
        quality_score = self._quality_score(score_values)
        gate_passed, gate_failures = self._quality_gate_status(score_values)
        selection_score = quality_score
        return CandidateMetrics(
            selection_score=selection_score,
            quality_score=quality_score,
            gate_passed=gate_passed,
            gate_failures="; ".join(gate_failures),
            ptm=ptm,
            iptm=iptm,
            target_plddt=target_plddt,
            ipsae=ipsae_metrics["ipsae"],
            ipsae_target_to_binder=ipsae_metrics["ipsae_target_to_binder"],
            ipsae_binder_to_target=ipsae_metrics["ipsae_binder_to_target"],
            ipsae_robust=ipsae_metrics["ipsae_robust"],
            ipsae_robust_target_to_binder=ipsae_metrics["ipsae_robust_target_to_binder"],
            ipsae_robust_binder_to_target=ipsae_metrics["ipsae_robust_binder_to_target"],
            ipsae_d0chn=ipsae_metrics["ipsae_d0chn"],
            ipsae_d0dom=ipsae_metrics["ipsae_d0dom"],
            iptm_d0chn=ipsae_metrics["iptm_d0chn"],
            pdockq=ipsae_metrics["pdockq"],
            pdockq2=ipsae_metrics["pdockq2"],
            lis=ipsae_metrics["lis"],
            n0res=ipsae_metrics["n0res"],
            n0chn=ipsae_metrics["n0chn"],
            n0dom=ipsae_metrics["n0dom"],
            d0res=ipsae_metrics["d0res"],
            d0chn=ipsae_metrics["d0chn"],
            d0dom=ipsae_metrics["d0dom"],
            nres_target=ipsae_metrics["nres_target"],
            nres_binder=ipsae_metrics["nres_binder"],
            dist_target=ipsae_metrics["dist_target"],
            dist_binder=ipsae_metrics["dist_binder"],
            interface_contacts=ipsae_metrics["interface_contacts"],
            pae_available=ipsae_metrics["pae_available"],
            pdb_path=str(pdb_path),
            json_path=str(json_path),
            pae_path=str(pae_path) if pae_path else "",
        )

    def compute_ipsae(self, structure_path: Path, pae_path: Optional[Path], pae, target_chain: str, binder_chain: str):
        default = self._empty_ipsae_metrics()
        structure = self._parse_ipsae_structure(structure_path)
        residues = structure["residues"]
        if not residues:
            return default

        pae_matrix = self._load_ipsae_pae(
            pae_path=pae_path,
            pae=pae,
            token_mask=structure["token_mask"],
            num_residues=len(residues),
        )
        if pae_matrix is None:
            return default

        plddt = self._load_ipsae_plddt(
            pae_path=pae_path,
            token_mask=structure["token_mask"],
            num_residues=len(residues),
            fallback_plddt=np.array([residue["plddt"] for residue in residues], dtype=float),
        )
        chains = np.array([residue["chainid"] for residue in residues])
        coordinates = np.array([residue["contact_coord"] for residue in residues], dtype=float)
        residue_types = np.array([residue["res"] for residue in residues])

        if pae_matrix.shape[0] != len(residues) or pae_matrix.shape[1] != len(residues):
            return default
        if target_chain not in chains or binder_chain not in chains:
            default["pae_available"] = True
            return default

        distances = np.sqrt(((coordinates[:, None, :] - coordinates[None, :, :]) ** 2).sum(axis=2))
        chain_types = self._classify_ipsae_chains(chains, residue_types)
        pair_type = (
            "nucleic_acid"
            if chain_types.get(target_chain) == "nucleic_acid"
            or chain_types.get(binder_chain) == "nucleic_acid"
            else "protein"
        )

        primary = self._compute_pair_ipsae_at_cutoff(
            cutoff=self.args.ipsae_pae_cutoff,
            target_chain=target_chain,
            binder_chain=binder_chain,
            chains=chains,
            residues=residues,
            pae_matrix=pae_matrix,
            distances=distances,
            plddt=plddt,
            pair_type=pair_type,
        )
        robust_cutoff = getattr(self.args, "ipsae_robust_pae_cutoff", 15.0)
        if robust_cutoff is None or robust_cutoff <= 0:
            robust = primary
        else:
            robust = self._compute_pair_ipsae_at_cutoff(
                cutoff=robust_cutoff,
                target_chain=target_chain,
                binder_chain=binder_chain,
                chains=chains,
                residues=residues,
                pae_matrix=pae_matrix,
                distances=distances,
                plddt=plddt,
                pair_type=pair_type,
            )

        primary.update(
            {
                "ipsae_robust": robust["ipsae"],
                "ipsae_robust_target_to_binder": robust["ipsae_target_to_binder"],
                "ipsae_robust_binder_to_target": robust["ipsae_binder_to_target"],
            }
        )
        return primary

    def _compute_pair_ipsae_at_cutoff(
        self,
        cutoff,
        target_chain,
        binder_chain,
        chains,
        residues,
        pae_matrix,
        distances,
        plddt,
        pair_type,
    ):
        forward = self._compute_directional_ipsae(
            chain1=target_chain,
            chain2=binder_chain,
            chains=chains,
            residues=residues,
            pae_matrix=pae_matrix,
            distances=distances,
            plddt=plddt,
            pair_type=pair_type,
            pae_cutoff=cutoff,
        )
        reverse = self._compute_directional_ipsae(
            chain1=binder_chain,
            chain2=target_chain,
            chains=chains,
            residues=residues,
            pae_matrix=pae_matrix,
            distances=distances,
            plddt=plddt,
            pair_type=pair_type,
            pae_cutoff=cutoff,
        )

        limiting = forward if forward["ipsae"] <= reverse["ipsae"] else reverse
        return {
            "ipsae": min(forward["ipsae"], reverse["ipsae"]),
            "ipsae_target_to_binder": forward["ipsae"],
            "ipsae_binder_to_target": reverse["ipsae"],
            "ipsae_robust": 0.0,
            "ipsae_robust_target_to_binder": 0.0,
            "ipsae_robust_binder_to_target": 0.0,
            "ipsae_d0chn": min(forward["ipsae_d0chn"], reverse["ipsae_d0chn"]),
            "ipsae_d0dom": min(forward["ipsae_d0dom"], reverse["ipsae_d0dom"]),
            "iptm_d0chn": min(forward["iptm_d0chn"], reverse["iptm_d0chn"]),
            "pdockq": max(forward["pdockq"], reverse["pdockq"]),
            "pdockq2": max(forward["pdockq2"], reverse["pdockq2"]),
            "lis": (forward["lis"] + reverse["lis"]) / 2.0,
            "n0res": limiting["n0res"],
            "n0chn": limiting["n0chn"],
            "n0dom": limiting["n0dom"],
            "d0res": limiting["d0res"],
            "d0chn": limiting["d0chn"],
            "d0dom": limiting["d0dom"],
            "nres_target": len(forward["pae_residues_chain1"]),
            "nres_binder": len(forward["pae_residues_chain2"]),
            "dist_target": len(forward["dist_residues_chain1"]),
            "dist_binder": len(forward["dist_residues_chain2"]),
            "interface_contacts": forward["dist_pair_count"] + reverse["dist_pair_count"],
            "pae_available": True,
        }

    def _quality_score(self, values: dict[str, float]):
        mode = getattr(self.args, "ranking", "ipsae")
        if mode == "composite":
            return 0.8 * self._clip_unit(values["iptm"]) + 0.2 * self._clip_unit(values["ptm"])
        if mode == "ipsae":
            return self._clip_unit(values.get("ipsae", 0.0))
        raise ValueError(f"Unknown ranking mode: {mode}")

    def _quality_gate_status(self, values: dict[str, float]):
        gates = [
            ("ipSAE_min", "ipsae", self.args.min_ipsae),
            ("target_pLDDT", "target_plddt", self.args.min_target_plddt),
        ]
        if getattr(self.args, "ranking", "ipsae") == "composite":
            gates = [("pTM", "ptm", self.args.min_ptm),
                     ("ipTM", "iptm", self.args.min_iptm)]
        failures = []
        for label, key, threshold in gates:
            if threshold is None or threshold <= 0:
                continue
            value = float(values.get(key, 0.0))
            if not math.isfinite(value):
                failures.append(f"{label} is not finite")
            elif value < threshold or (getattr(self.args, "ranking", "ipsae") == "composite" and value == threshold):
                failures.append(f"{label} {value:.3f} < {threshold:.3f}")
        return not failures, failures

    @staticmethod
    def _clip_unit(value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Non-finite confidence score")
        return min(max(value, 0.0), 1.0)

    def _empty_ipsae_metrics(self):
        return {
            "ipsae": 0.0,
            "ipsae_target_to_binder": 0.0,
            "ipsae_binder_to_target": 0.0,
            "ipsae_robust": 0.0,
            "ipsae_robust_target_to_binder": 0.0,
            "ipsae_robust_binder_to_target": 0.0,
            "ipsae_d0chn": 0.0,
            "ipsae_d0dom": 0.0,
            "iptm_d0chn": 0.0,
            "pdockq": 0.0,
            "pdockq2": 0.0,
            "lis": 0.0,
            "n0res": 0,
            "n0chn": 0,
            "n0dom": 0,
            "d0res": 0.0,
            "d0chn": 0.0,
            "d0dom": 0.0,
            "nres_target": 0,
            "nres_binder": 0,
            "dist_target": 0,
            "dist_binder": 0,
            "interface_contacts": 0,
            "pae_available": False,
        }

    def _parse_ipsae_structure(self, structure_path: Path):
        records = (
            self._parse_cif_atom_records(structure_path)
            if structure_path.suffix.lower() == ".cif"
            else self._parse_pdb_atom_records(structure_path)
        )
        residue_entries = {}
        residue_order = []
        token_mask = []

        for atom in records:
            if atom is None:
                token_mask.append(0)
                continue

            residue_name = atom["residue_name"]
            atom_name = atom["atom_name"]
            if residue_name == "LIG" or atom["residue_seq_num"] is None:
                token_mask.append(0)
                continue

            key = (atom["chain_id"], atom["residue_seq_num"], residue_name)
            if key not in residue_entries:
                residue_entries[key] = {
                    "res": residue_name,
                    "chainid": atom["chain_id"],
                    "resnum": atom["residue_seq_num"],
                    "residue": f"{residue_name:3}   {atom['chain_id']:3} {atom['residue_seq_num']:4}",
                    "token_coord": None,
                    "contact_coord": None,
                    "plddt": 0.0,
                }
                residue_order.append(key)

            entry = residue_entries[key]
            if atom_name == "CA" or "C1" in atom_name:
                token_mask.append(1)
                entry["token_coord"] = atom["coord"]
                entry["plddt"] = atom["bfactor"]

            if atom_name == "CB" or "C3" in atom_name or (residue_name == "GLY" and atom_name == "CA"):
                entry["contact_coord"] = atom["coord"]

            if atom_name != "CA" and "C1" not in atom_name and residue_name not in self._ipsae_residue_set():
                token_mask.append(0)

        residues = []
        for key in residue_order:
            entry = residue_entries[key]
            if entry["token_coord"] is None:
                continue
            if entry["contact_coord"] is None:
                entry["contact_coord"] = entry["token_coord"]
            residues.append(entry)

        return {"residues": residues, "token_mask": np.asarray(token_mask, dtype=bool)}

    def _parse_pdb_atom_records(self, pdb_path: Path):
        records = []
        for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            try:
                residue_seq_num = int(line[22:26].strip())
                coord = np.array(
                    [
                        float(line[30:38].strip()),
                        float(line[38:46].strip()),
                        float(line[46:54].strip()),
                    ],
                    dtype=float,
                )
                bfactor = float(line[60:66].strip() or 0.0)
            except ValueError:
                continue
            records.append(
                {
                    "atom_num": int(line[6:11].strip() or 0),
                    "atom_name": line[12:16].strip(),
                    "residue_name": line[17:20].strip(),
                    "chain_id": line[21].strip(),
                    "residue_seq_num": residue_seq_num,
                    "coord": coord,
                    "bfactor": bfactor,
                }
            )
        return records

    def _parse_cif_atom_records(self, cif_path: Path):
        records = []
        field_dict = {}
        for line in cif_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line.startswith("_atom_site."):
                field_dict[line.split(".", 1)[1]] = len(field_dict)
                continue
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            parts = line.split()
            try:
                residue_seq = parts[field_dict["label_seq_id"]]
                if residue_seq == ".":
                    records.append(None)
                    continue
                chain_key = "auth_asym_id" if "auth_asym_id" in field_dict else "label_asym_id"
                bfactor = 0.0
                if "B_iso_or_equiv" in field_dict:
                    bfactor = float(parts[field_dict["B_iso_or_equiv"]])
                records.append(
                    {
                        "atom_num": int(parts[field_dict["id"]]),
                        "atom_name": parts[field_dict["label_atom_id"]],
                        "residue_name": parts[field_dict["label_comp_id"]],
                        "chain_id": parts[field_dict[chain_key]],
                        "residue_seq_num": int(residue_seq),
                        "coord": np.array(
                            [
                                float(parts[field_dict["Cartn_x"]]),
                                float(parts[field_dict["Cartn_y"]]),
                                float(parts[field_dict["Cartn_z"]]),
                            ],
                            dtype=float,
                        ),
                        "bfactor": bfactor,
                    }
                )
            except (KeyError, IndexError, ValueError):
                continue
        return records

    def _load_ipsae_pae(self, pae_path: Optional[Path], pae, token_mask: np.ndarray, num_residues: int):
        pae_matrix = None
        if pae_path and pae_path.exists():
            try:
                with np.load(pae_path) as data:
                    key = "pae" if "pae" in data else data.files[0]
                    pae_matrix = np.asarray(data[key], dtype=float)
            except Exception:
                pae_matrix = None
        if pae_matrix is None and pae is not None:
            pae_matrix = np.asarray(pae, dtype=float)

        if (pae_matrix is None or pae_matrix.ndim != 2
                or pae_matrix.shape[0] != pae_matrix.shape[1]
                or not np.isfinite(pae_matrix).all() or (pae_matrix < 0).any()):
            return None
        if token_mask.size == pae_matrix.shape[0] and int(token_mask.sum()) == num_residues:
            return pae_matrix[np.ix_(token_mask, token_mask)]
        if pae_matrix.shape == (num_residues, num_residues):
            return pae_matrix
        return None

    def _load_ipsae_plddt(self, pae_path: Optional[Path], token_mask: np.ndarray, num_residues: int, fallback_plddt):
        plddt = None
        plddt_path = self._infer_plddt_npz_path(pae_path) if pae_path else None
        if plddt_path and plddt_path.exists():
            try:
                with np.load(plddt_path) as data:
                    key = "plddt" if "plddt" in data else data.files[0]
                    raw_plddt = np.asarray(data[key], dtype=float)
                raw_max = float(np.max(raw_plddt)) if raw_plddt.size else 0.0
                if raw_max <= 1.0:
                    raw_plddt = raw_plddt * 100.0
                if token_mask.size == raw_plddt.shape[0] and int(token_mask.sum()) == num_residues:
                    plddt = raw_plddt[token_mask]
                elif raw_plddt.shape[0] >= num_residues:
                    plddt = raw_plddt[:num_residues]
            except Exception:
                plddt = None
        if plddt is None:
            plddt = np.asarray(fallback_plddt, dtype=float)
            fallback_max = float(np.max(plddt)) if plddt.size else 0.0
            if fallback_max <= 1.0:
                plddt = plddt * 100.0
        return plddt

    def _infer_plddt_npz_path(self, pae_path: Optional[Path]):
        if pae_path is None:
            return None
        candidates = []
        if "pae" in pae_path.name:
            candidates.append(pae_path.with_name(pae_path.name.replace("pae", "plddt", 1)))
        candidates.extend(sorted(pae_path.parent.glob("*plddt*.npz")))
        return next((path for path in candidates if path.exists()), candidates[0] if candidates else None)

    def _compute_directional_ipsae(
        self,
        chain1,
        chain2,
        chains,
        residues,
        pae_matrix,
        distances,
        plddt,
        pair_type,
        pae_cutoff,
    ):
        mask1 = chains == chain1
        mask2 = chains == chain2
        num_res = len(chains)
        n0chn = int(mask1.sum() + mask2.sum())
        d0chn = self._calc_ipsae_d0(n0chn, pair_type)
        ptm_d0chn = self._ptm_transform(pae_matrix, d0chn)
        valid_matrix = np.outer(mask1, mask2) & (pae_matrix < pae_cutoff)

        pae_residues_1 = set()
        pae_residues_2 = set()
        dist_residues_1 = set()
        dist_residues_2 = set()
        dist_pair_count = 0
        iptm_byres = np.zeros(num_res)
        ipsae_d0chn_byres = np.zeros(num_res)

        for i in np.where(mask1)[0]:
            valid_pairs_ipsae = valid_matrix[i]
            iptm_byres[i] = ptm_d0chn[i, mask2].mean() if mask2.any() else 0.0
            ipsae_d0chn_byres[i] = ptm_d0chn[i, valid_pairs_ipsae].mean() if valid_pairs_ipsae.any() else 0.0
            if valid_pairs_ipsae.any():
                pae_residues_1.add(int(residues[i]["resnum"]))
                for j in np.where(valid_pairs_ipsae)[0]:
                    pae_residues_2.add(int(residues[j]["resnum"]))

            valid_dist_pairs = mask2 & (pae_matrix[i] < pae_cutoff) & (
                distances[i] < self.args.ipsae_dist_cutoff
            )
            dist_pair_count += int(valid_dist_pairs.sum())
            if valid_dist_pairs.any():
                dist_residues_1.add(int(residues[i]["resnum"]))
                for j in np.where(valid_dist_pairs)[0]:
                    dist_residues_2.add(int(residues[j]["resnum"]))

        n0dom = len(pae_residues_1) + len(pae_residues_2)
        d0dom = self._calc_ipsae_d0(n0dom, pair_type)
        ptm_d0dom = self._ptm_transform(pae_matrix, d0dom)

        n0res_byres = valid_matrix.sum(axis=1)
        d0res_byres = self._calc_ipsae_d0_array(n0res_byres, pair_type)
        ipsae_d0dom_byres = np.zeros(num_res)
        ipsae_d0res_byres = np.zeros(num_res)
        for i in np.where(mask1)[0]:
            valid_pairs = valid_matrix[i]
            if not valid_pairs.any():
                continue
            ipsae_d0dom_byres[i] = ptm_d0dom[i, valid_pairs].mean()
            ipsae_d0res_byres[i] = self._ptm_transform(pae_matrix[i], d0res_byres[i])[valid_pairs].mean()

        best_idx = int(np.argmax(ipsae_d0res_byres))
        return {
            "ipsae": float(ipsae_d0res_byres[best_idx]),
            "ipsae_d0chn": float(ipsae_d0chn_byres[int(np.argmax(ipsae_d0chn_byres))]),
            "ipsae_d0dom": float(ipsae_d0dom_byres[int(np.argmax(ipsae_d0dom_byres))]),
            "iptm_d0chn": float(iptm_byres[int(np.argmax(iptm_byres))]),
            "n0res": int(n0res_byres[best_idx]),
            "n0chn": n0chn,
            "n0dom": int(n0dom),
            "d0res": float(d0res_byres[best_idx]),
            "d0chn": float(d0chn),
            "d0dom": float(d0dom),
            "pdockq": self._compute_pdockq(chain1, chain2, chains, distances, plddt),
            "pdockq2": self._compute_pdockq2(chain1, chain2, chains, distances, pae_matrix, plddt),
            "lis": self._compute_lis(chain1, chain2, chains, pae_matrix),
            "pae_residues_chain1": pae_residues_1,
            "pae_residues_chain2": pae_residues_2,
            "dist_residues_chain1": dist_residues_1,
            "dist_residues_chain2": dist_residues_2,
            "dist_pair_count": dist_pair_count,
        }

    def _compute_pdockq(self, chain1, chain2, chains, distances, plddt):
        unique_residues = set()
        pair_count = 0
        for i in np.where(chains == chain1)[0]:
            valid_pairs = (chains == chain2) & (distances[i] <= self.args.pdockq_dist_cutoff)
            pair_count += int(valid_pairs.sum())
            if valid_pairs.any():
                unique_residues.add(i)
                unique_residues.update(np.where(valid_pairs)[0].tolist())
        if pair_count == 0 or not unique_residues:
            return 0.0
        mean_plddt = float(plddt[list(unique_residues)].mean())
        x = mean_plddt * math.log10(pair_count)
        return float(0.724 / (1 + math.exp(-0.052 * (x - 152.611))) + 0.018)

    def _compute_pdockq2(self, chain1, chain2, chains, distances, pae_matrix, plddt):
        unique_residues = set()
        pair_count = 0
        ptm_sum = 0.0
        for i in np.where(chains == chain1)[0]:
            valid_pairs = (chains == chain2) & (distances[i] <= self.args.pdockq_dist_cutoff)
            if valid_pairs.any():
                pair_count += int(valid_pairs.sum())
                unique_residues.add(i)
                unique_residues.update(np.where(valid_pairs)[0].tolist())
                ptm_sum += float(self._ptm_transform(pae_matrix[i][valid_pairs], 10.0).sum())
        if pair_count == 0 or not unique_residues:
            return 0.0
        mean_plddt = float(plddt[list(unique_residues)].mean())
        mean_ptm = ptm_sum / pair_count
        x = mean_plddt * mean_ptm
        return float(1.31 / (1 + math.exp(-0.075 * (x - 84.733))) + 0.005)

    def _compute_lis(self, chain1, chain2, chains, pae_matrix):
        mask = (chains[:, None] == chain1) & (chains[None, :] == chain2)
        selected_pae = pae_matrix[mask]
        if selected_pae.size == 0:
            return 0.0
        valid_pae = selected_pae[selected_pae < 12.0]
        if valid_pae.size == 0:
            return 0.0
        return float(np.mean((12.0 - valid_pae) / 12.0))

    @staticmethod
    def _ptm_transform(values, d0):
        d0 = max(float(d0), 1e-8)
        return 1.0 / (1.0 + (np.asarray(values, dtype=float) / d0) ** 2.0)

    @staticmethod
    def _calc_ipsae_d0(length, pair_type):
        length = float(length)
        min_value = 2.0 if pair_type == "nucleic_acid" else 1.0
        if length > 27:
            d0 = 1.24 * (length - 15) ** (1.0 / 3.0) - 1.8
        else:
            d0 = 1.0
        return max(min_value, d0)

    @staticmethod
    def _calc_ipsae_d0_array(lengths, pair_type):
        lengths = np.maximum(26.0, np.asarray(lengths, dtype=float))
        min_value = 2.0 if pair_type == "nucleic_acid" else 1.0
        return np.maximum(min_value, 1.24 * (lengths - 15) ** (1.0 / 3.0) - 1.8)

    @staticmethod
    def _ipsae_residue_set():
        return {
            "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
            "DA", "DC", "DT", "DG", "A", "C", "U", "G",
        }

    @staticmethod
    def _classify_ipsae_chains(chains, residue_types):
        nucleic_residues = {"DA", "DC", "DT", "DG", "A", "C", "U", "G"}
        chain_types = {}
        _, first_idx = np.unique(chains, return_index=True)
        for chain in chains[np.sort(first_idx)]:
            chain_residues = residue_types[chains == chain]
            chain_types[chain] = "nucleic_acid" if any(res in nucleic_residues for res in chain_residues) else "protein"
        return chain_types

    def _chordflow_cmd(self, task, pdb_path: Path, save_dir: Path, num_designs: int, seed: int, extra_overrides=None):
        overrides = [
            f"task={task}",
            f"inference.task={task}",
            f"flowmatcher.task={task}",
            f"pdb_path={pdb_path}",
            f"save_dir={save_dir}",
            f"flowmatcher.inference_write_dir={save_dir}",
            f"inference.num_designs={num_designs}",
            f"inference.seed={seed}",
            f"weights={self.args.weights}",
            f"inference.ckpt_path={self.args.ckpt_path}",
        ]
        if extra_overrides:
            overrides.extend(extra_overrides)
        return [self.args.python_exec, self.args.chordflow_script, *overrides]

    def _run_command(self, cmd, label: str, cwd=None):
        self.log(f"Running {label}: {' '.join(map(str, cmd))}")
        started = time.time()
        result = subprocess.run(
            [str(item) for item in cmd],
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        log_path = self.work_dir / f"{label}_{int(started)}.log"
        log_path.write_text(
            "\n".join(
                [
                    "COMMAND:",
                    " ".join(map(str, cmd)),
                    "",
                    "STDOUT:",
                    result.stdout,
                    "",
                    "STDERR:",
                    result.stderr,
                ]
            ),
            encoding="utf-8",
        )
        if result.returncode != 0:
            raise RuntimeError(f"{label} failed with exit code {result.returncode}. See {log_path}")
        self.log(f"{label} finished in {time.time() - started:.1f}s.")

    def _try_write_with_peptidebuilder(self, sequence: str, ss: str, out_pdb: Path):
        try:
            import PeptideBuilder
            from PeptideBuilder import Geometry
        except ImportError:
            return False

        phis, psis = self._phi_psi_from_ss(ss)
        try:
            structure = PeptideBuilder.make_structure(sequence, phis, psis)
        except Exception:
            try:
                first_geo = self._peptidebuilder_geometry(Geometry, sequence[0])
                structure = PeptideBuilder.initialize_res(first_geo)
                for idx, aa in enumerate(sequence[1:], start=1):
                    geo = self._peptidebuilder_geometry(Geometry, aa)
                    PeptideBuilder.add_residue(
                        structure,
                        geo,
                        phi=phis[idx],
                        psi_im1=psis[idx - 1],
                        omega=180.0,
                    )
            except Exception:
                return False

        for chain in structure.get_chains():
            chain.id = "A"
            break
        io = PDBIO()
        io.set_structure(structure)
        io.save(str(out_pdb))
        return True

    def _peptidebuilder_geometry(self, geometry_module, aa: str):
        try:
            return geometry_module.geometry(aa)
        except Exception:
            return geometry_module.geometry(AA1_TO_AA3[aa])

    def _write_backbone_pdb(self, sequence: str, ss: str, out_pdb: Path):
        atom_id = 1
        lines = []
        for idx, aa in enumerate(sequence, start=1):
            ca = self._fallback_ca_position(idx - 1, ss[idx - 1])
            tangent = self._unit_vector(self._fallback_ca_position(idx, ss[idx - 1]) - ca)
            normal = np.array([-tangent[1], tangent[0], 0.0])
            normal = self._unit_vector(normal if np.linalg.norm(normal) > 1e-6 else np.array([0.0, 1.0, 0.0]))

            atoms = {
                "N": ca - 1.25 * tangent + 0.35 * normal,
                "CA": ca,
                "C": ca + 1.35 * tangent - 0.25 * normal,
                "O": ca + 2.05 * tangent - 0.85 * normal,
            }
            resname = AA1_TO_AA3.get(aa, "GLY")
            for atom_name, xyz in atoms.items():
                element = atom_name[0]
                lines.append(
                    f"ATOM  {atom_id:5d} {atom_name:^4s} {resname:>3s} A{idx:4d}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 50.00           {element:>2s}"
                )
                atom_id += 1
        lines.append("TER")
        lines.append("END")
        out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _fallback_ca_position(self, zero_idx: int, ss_char: str):
        if ss_char == "H":
            angle = math.radians(100.0 * zero_idx)
            return np.array([2.3 * math.cos(angle), 2.3 * math.sin(angle), 1.5 * zero_idx])
        if ss_char == "E":
            return np.array([3.8 * zero_idx, 0.8 * ((-1) ** zero_idx), 0.0])
        return np.array([3.75 * zero_idx, 0.5 * math.sin(zero_idx), 0.35 * math.cos(zero_idx * 0.7)])

    def _phi_psi_from_ss(self, ss: str):
        phi = []
        psi = []
        for char in ss:
            if char == "H":
                phi.append(-60.0)
                psi.append(-45.0)
            elif char == "E":
                phi.append(-135.0)
                psi.append(135.0)
            else:
                phi.append(-75.0)
                psi.append(145.0)
        return phi, psi

    def _normalize_sequence(self, sequence: str, allow_x=False):
        sequence = "".join(sequence.split()).upper()
        allowed = set(AA1_TO_AA3)
        if allow_x:
            allowed.add("X")
        invalid = sorted({aa for aa in sequence if aa not in allowed})
        if invalid:
            raise ValueError(f"Unsupported residue codes: {invalid}")
        return sequence

    def _normalize_secondary_structure(self, ss_tendency: str, length: int):
        if not ss_tendency:
            return "C" * length
        ss_path = Path(ss_tendency)
        try:
            is_ss_file = len(ss_tendency) < 240 and ss_path.exists()
        except OSError:
            is_ss_file = False
        if is_ss_file:
            ss_tendency = ss_path.read_text(encoding="utf-8").strip()
        ss = "".join(ss_tendency.split()).upper()
        ss = ss.replace("A", "H").replace("B", "E").replace("L", "C").replace("-", "C")
        ss = "".join(char if char in {"H", "E", "C"} else "C" for char in ss)
        if len(ss) < length:
            ss += "C" * (length - len(ss))
        return ss[:length]

    def _check_external_tools(self):
        if not Path(self.args.chordflow_script).exists():
            raise FileNotFoundError(f"ChordFlow script not found: {self.args.chordflow_script}")
        if not Path(self.args.ckpt_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.args.ckpt_path}")
        if shutil.which(self.args.boltz_exec) is None:
            raise FileNotFoundError(f"Boltz executable not found in PATH: {self.args.boltz_exec}")

    def _prepare_work_dir(self, output_dir: Path):
        if output_dir.exists() and self.args.overwrite:
            shutil.rmtree(output_dir)
        if output_dir.exists() and any(output_dir.iterdir()) and not self.args.overwrite:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            output_dir = output_dir.with_name(f"{output_dir.name}_{stamp}")
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir.resolve()

    def _validate_binder_length_config(self):
        binder_len = int(self.args.binder_len)
        min_len = getattr(self.args, "binder_len_min", None)
        max_len = getattr(self.args, "binder_len_max", None)

        if binder_len <= 0:
            raise ValueError("generation.binder_len must be positive.")
        if min_len is None and max_len is None:
            return

        min_len = binder_len if min_len is None else int(min_len)
        max_len = binder_len if max_len is None else int(max_len)
        if min_len <= 0 or max_len <= 0:
            raise ValueError("generation.binder_len_min and generation.binder_len_max must be positive.")
        if min_len > max_len:
            raise ValueError("generation.binder_len_min must be <= generation.binder_len_max.")

        self.args.binder_len_min = min_len
        self.args.binder_len_max = max_len

    def _uses_binder_length_range(self):
        return (
            getattr(self.args, "binder_len_min", None) is not None
            or getattr(self.args, "binder_len_max", None) is not None
        )

    def _sample_binder_length(self, seed=None):
        if not self._uses_binder_length_range():
            return int(self.args.binder_len)
        rng = random.Random(seed) if seed is not None else random
        return rng.randint(int(self.args.binder_len_min), int(self.args.binder_len_max))

    def _init_csv(self):
        headers = [
            "initial_id",
            "cycle",
            "candidate_id",
            "selection_score",
            "quality_score",
            "gate_passed",
            "gate_failures",
            "ptm",
            "iptm",
            "target_plddt",
            "ipsae",
            "ipsae_target_to_binder",
            "ipsae_binder_to_target",
            "ipsae_robust",
            "ipsae_robust_target_to_binder",
            "ipsae_robust_binder_to_target",
            "ipsae_d0chn",
            "ipsae_d0dom",
            "iptm_d0chn",
            "pdockq",
            "pdockq2",
            "lis",
            "n0res",
            "n0chn",
            "n0dom",
            "d0res",
            "d0chn",
            "d0dom",
            "nres_target",
            "nres_binder",
            "dist_target",
            "dist_binder",
            "interface_contacts",
            "pae_available",
            "binder_sequence",
            "pdb_path",
            "json_path",
            "pae_path",
            "timestamp",
        ]
        with self.metrics_csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(headers)

    def _record_cycle_candidates(self, initial_id: str, cycle: int, candidates):
        with self.metrics_csv.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            for candidate in candidates:
                metrics = candidate.metrics
                writer.writerow(
                    [
                        initial_id,
                        cycle,
                        candidate.candidate_id,
                        f"{metrics.selection_score:.6f}",
                        f"{metrics.quality_score:.6f}",
                        int(metrics.gate_passed),
                        metrics.gate_failures,
                        f"{metrics.ptm:.6f}",
                        f"{metrics.iptm:.6f}",
                        f"{metrics.target_plddt:.6f}",
                        f"{metrics.ipsae:.6f}",
                        f"{metrics.ipsae_target_to_binder:.6f}",
                        f"{metrics.ipsae_binder_to_target:.6f}",
                        f"{metrics.ipsae_robust:.6f}",
                        f"{metrics.ipsae_robust_target_to_binder:.6f}",
                        f"{metrics.ipsae_robust_binder_to_target:.6f}",
                        f"{metrics.ipsae_d0chn:.6f}",
                        f"{metrics.ipsae_d0dom:.6f}",
                        f"{metrics.iptm_d0chn:.6f}",
                        f"{metrics.pdockq:.6f}",
                        f"{metrics.pdockq2:.6f}",
                        f"{metrics.lis:.6f}",
                        metrics.n0res,
                        metrics.n0chn,
                        metrics.n0dom,
                        f"{metrics.d0res:.6f}",
                        f"{metrics.d0chn:.6f}",
                        f"{metrics.d0dom:.6f}",
                        metrics.nres_target,
                        metrics.nres_binder,
                        metrics.dist_target,
                        metrics.dist_binder,
                        metrics.interface_contacts,
                        int(metrics.pae_available),
                        candidate.binder_seq,
                        candidate.pdb_path,
                        metrics.json_path,
                        metrics.pae_path,
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                    ]
                )

    def _write_summary(self, candidates):
        payload = []
        for candidate in candidates:
            item = asdict(candidate)
            item["metrics"] = asdict(candidate.metrics)
            payload.append(item)
        self.summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _copy_final(self, initial_id: str, candidate: Candidate, prefix: str):
        final_dir = self.work_dir / "03_final"
        final_dir.mkdir(parents=True, exist_ok=True)
        score = candidate.metrics.selection_score
        out_path = final_dir / f"{prefix}_{initial_id}_score{score:.4f}.pdb"
        shutil.copy2(candidate.pdb_path, out_path)
        self.log(f"Saved {prefix} candidate: {out_path}")

    def _is_success(self, metrics: CandidateMetrics):
        return metrics.gate_passed

    def _find_pdbs(self, root: Path, exclude_names=None):
        exclude_names = exclude_names or set()
        return sorted(
            path
            for path in root.rglob("*.pdb")
            if path.name not in exclude_names and not path.name.endswith("_hotspots.pdb")
        )

    def _find_prediction_dirs(self, root: Path):
        dirs = []
        for current, _, files in os.walk(root):
            has_structure = any(name.endswith((".pdb", ".cif")) for name in files)
            has_json = any(name.endswith(".json") for name in files)
            if has_structure and has_json:
                dirs.append(Path(current))
        return sorted(dirs)

    def _find_first_file(self, root: Path, suffix: str):
        return next((path for path in sorted(root.rglob(f"*{suffix}")) if path.is_file()), None)

    def _find_confidence_json(self, root: Path):
        jsons = sorted(root.rglob("*.json"))
        confidence = [path for path in jsons if "confidence" in path.name.lower()]
        return confidence[0] if confidence else (jsons[0] if jsons else None)

    def _find_pae_npz(self, root: Path):
        npzs = sorted(root.rglob("*.npz"))
        pae_files = [path for path in npzs if "pae" in path.stem.lower()]
        return pae_files[0] if pae_files else None

    def _extract_seq_index(self, path: Path):
        for part in [path.name, *[parent.name for parent in path.parents]]:
            if part.startswith("seq_"):
                try:
                    return int(part.split("_", 1)[1].split(".")[0])
                except ValueError:
                    continue
        return None

    def _read_fasta_sequences(self, fasta_path: Path):
        sequences = []
        current = []
        for line in fasta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    sequences.append("".join(current))
                    current = []
                continue
            current.append(line)
        if current:
            sequences.append("".join(current))
        return sequences

    def _load_json(self, json_path: Path):
        try:
            return json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _first_number(self, data: dict[str, Any], keys):
        for key in keys:
            if key in data and isinstance(data[key], (int, float)):
                return float(data[key])
        return 0.0

    def _extract_pair_metric(self, data, key: str, chain_a: str, chain_b: str):
        pair = data.get(key)
        if isinstance(pair, list):
            try:
                return float(pair[0][1])
            except (IndexError, TypeError, ValueError):
                return None
        if not isinstance(pair, dict):
            return None
        for left, right in [(chain_a, chain_b), (chain_b, chain_a), ("0", "1"), ("1", "0")]:
            value = pair.get(left, {}).get(right) if isinstance(pair.get(left), dict) else None
            if isinstance(value, (int, float)):
                return float(value)
        return None

    def _extract_chain_plddt(self, data, chain_id: str):
        for key in ["per_chain_plddt", "chain_plddt", "chains_plddt"]:
            value = data.get(key)
            if isinstance(value, dict):
                for candidate_key in [chain_id, "0" if chain_id == "A" else "1"]:
                    if isinstance(value.get(candidate_key), (int, float)):
                        return float(value[candidate_key])
            if isinstance(value, list):
                idx = 0 if chain_id == "A" else 1
                if len(value) > idx and isinstance(value[idx], (int, float)):
                    return float(value[idx])
        return None

    def _extract_pae(self, data):
        for key in ["pae", "predicted_aligned_error", "aligned_error"]:
            value = data.get(key)
            if value is None:
                continue
            try:
                arr = np.asarray(value, dtype=float)
            except Exception:
                continue
            if arr.ndim == 2:
                return arr
        return None

    def _mean_chain_plddt_from_pdb(self, pdb_path: Path, chain_id: str):
        try:
            model = PDBParser(QUIET=True).get_structure("pred", str(pdb_path))[0]
            if chain_id not in model:
                return 0.0
            values = [
                atom.bfactor
                for residue in model[chain_id]
                if is_aa(residue, standard=True)
                for atom in residue
                if atom.name == "CA"
            ]
            return float(np.mean(values)) if values else 0.0
        except Exception:
            return 0.0

    def _as_unit_score(self, value):
        value = 0.0 if value is None else float(value)
        return value / 100.0 if value > 1.0 else value

    def _unit_vector(self, vector):
        norm = np.linalg.norm(vector)
        if norm < 1e-8:
            return np.array([1.0, 0.0, 0.0])
        return vector / norm

    def _make_seed(self):
        if self.args.seed == "random":
            return random.randint(0, 2**32 - 1)
        seed = int(self.args.seed)
        self.args.seed = str(seed + 1)
        return seed

    def log(self, message: str):
        print(f"[*] {message}")
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    def _write_resolved_config(self):
        resolved_config = getattr(self.args, "resolved_config", "")
        if resolved_config:
            (self.work_dir / "induceflow_config.yaml").write_text(resolved_config, encoding="utf-8")


def build_induceflow_args(cfg: DictConfig, run_index: Optional[int] = None, run_ordinal: int = 0):
    resolved = OmegaConf.to_container(cfg, resolve=True)
    flat = {}
    for section in ["paths", "tools", "generation", "scoring", "optimization"]:
        flat.update(resolved.get(section, {}) or {})

    from model.weights import get_weights

    flat.setdefault("weights", "peptide")
    spec = get_weights(flat["weights"])
    if spec.monomer:
        raise ValueError("InduceFlow requires peptide or binder weights")
    if not flat.get("ckpt_path"):
        flat["ckpt_path"] = str(Path(flat.get("weights_dir", "ckpt")) / spec.filename)

    runner = resolved.get("runner", {}) or {}
    if run_index is not None:
        output_root = Path(str(flat.get("output_dir", "induceflow_results")))
        index_width = int(runner.get("index_width", 3))
        run_prefix = str(runner.get("run_prefix", "run"))
        run_name = f"{run_prefix}_{run_index:0{index_width}d}"
        flat["output_dir"] = str(output_root / run_name)
        flat["run_index"] = run_index
        flat["run_name"] = run_name

        seed = str(flat.get("seed", "random"))
        if seed != "random" and bool(runner.get("increment_seed_per_run", True)):
            flat["seed"] = str(int(seed) + int(run_ordinal))

    target = resolved.get("target", {}) or {}
    flat["target_seq"] = target.get("sequence", "")
    flat["ss_tendency"] = target.get("ss_tendency", "")
    flat["target_chain"] = target.get("target_chain", "A")
    flat["binder_chain"] = target.get("binder_chain", "B")

    if flat.get("python_exec") in {None, "", "auto"}:
        flat["python_exec"] = sys.executable

    target_seq = "".join(str(flat.get("target_seq", "")).split())
    if not target_seq:
        raise ValueError("Hydra config target.sequence is required.")
    flat["target_seq"] = target_seq
    flat["resolved_config"] = OmegaConf.to_yaml(cfg, resolve=True)
    return SimpleNamespace(**flat)


def get_runner_settings(cfg: DictConfig):
    resolved = OmegaConf.to_container(cfg.get("runner", {}), resolve=True) or {}
    settings = {
        "num_runs": int(resolved.get("num_runs", 1)),
        "start_index": int(resolved.get("start_index", 0)),
        "continue_on_error": bool(resolved.get("continue_on_error", False)),
    }
    if settings["num_runs"] <= 0:
        raise ValueError("runner.num_runs must be positive.")
    return settings


@hydra.main(version_base=None, config_path="config", config_name="induceflow")
def main(cfg: DictConfig):
    runner = get_runner_settings(cfg)
    failures = []

    for ordinal in range(runner["num_runs"]):
        run_index = runner["start_index"] + ordinal
        indexed_run = run_index if runner["num_runs"] > 1 else None
        args = build_induceflow_args(cfg, run_index=indexed_run, run_ordinal=ordinal)
        if runner["num_runs"] > 1:
            print(f"[*] Starting InduceFlow run {ordinal + 1}/{runner['num_runs']}: {args.output_dir}")
        try:
            InduceFlow(args).run()
        except Exception as exc:
            failures.append((run_index, exc))
            if not runner["continue_on_error"]:
                raise
            print(f"[*] InduceFlow run {run_index} failed: {exc}")

    if failures:
        failed = ", ".join(f"{idx}: {exc}" for idx, exc in failures)
        raise RuntimeError(f"{len(failures)} InduceFlow run(s) failed: {failed}")


if __name__ == "__main__":
    main()
