"""Recompute the monomer comparisons from the numerical records in benchmarks/monomer."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "monomer"
MONOMERS = {"monomer", "monomer_ipa", "monomer_mlp"}
METHODS = {"ChordFlow", "RFdiffusion", "Chroma", "FrameFlow", "FoldFlow", "MultiFlow"}


def number(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"Invalid measurement {value!r}")
    return x


def best_of_eight(row):
    return min(number(row[f"scrmsd_{i}"]) for i in range(1, 9))


def success(values):
    passed = sum(d < 2.0 for d in values)
    return dict(passed=passed, n=len(values), percent=round(100 * passed / len(values), 6))


def grouped(filename, group, identifier, expected):
    datasets = defaultdict(list)
    seen = set()
    with (ROOT / filename).open(newline="") as source:
        for row in csv.DictReader(source):
            key = row[group], row["length"], row[identifier]
            if key in seen:
                raise ValueError(f"Duplicate record {key}")
            seen.add(key)
            datasets[row[group]].append(row)
    if set(datasets) != expected:
        raise ValueError(f"Unexpected groups in {filename}")
    return datasets


def generation(rows, lengths):
    by_length = defaultdict(list)
    for row in rows:
        by_length[int(row["length"])].append(best_of_eight(row))
    if {k: len(v) for k, v in by_length.items()} != {length: 100 for length in lengths}:
        raise ValueError("Expected 100 distinct backbones at each length")
    return {
        "overall": success([x for values in by_length.values() for x in values]),
        "by_length": {str(k): {**success(v), "median_min_scrmsd": round(median(v), 6)}
                      for k, v in sorted(by_length.items())},
    }


def inverse(rows, prefix=""):
    recovery = [number(x[prefix + "native_recovery"]) for x in rows]
    if max(recovery) > 1:
        raise ValueError("Recovery must be a fraction")
    rmsd = [number(x[prefix + "scrmsd"]) for x in rows]
    return {**success(rmsd), "mean_scrmsd": round(mean(rmsd), 6),
            "mean_recovery_percent": round(100 * mean(recovery), 6)}


def summarize():
    benchmark = grouped("benchmark.csv", "method", "backbone", METHODS)
    ablations = grouped("ablations.csv", "weights", "sample", MONOMERS)
    folding = grouped("inverse_folding.csv", "weights", "pdb_id", MONOMERS)
    references = {(r["pdb_id"], int(r["length"])) for r in folding["monomer"]}
    if len(references) != 449 or len({k for k, _ in references}) != 449:
        raise ValueError("Expected 449 distinct inverse-folding inputs")
    result = {
        "benchmark": {name: generation(rows, [100, 200, 300, 400, 500])
                      for name, rows in benchmark.items()},
        "ablations": {},
    }
    for name, rows in ablations.items():
        inputs = folding[name]
        if {(r["pdb_id"], int(r["length"])) for r in inputs} != references:
            raise ValueError(f"Unmatched inverse-folding set for {name}")
        included = [x for x in rows if x["in_summary"] == "1"]
        archived_inputs = [x for x in inputs if x["in_summary"] == "1"]
        clusters = Counter(r["cluster_representative"] for r in included if r["cluster_representative"])
        archived = success([number(r["codesign_scrmsd"]) for r in included])
        if sum(clusters.values()) != archived["passed"]:
            raise ValueError(f"Cluster membership count disagrees with the archived run for {name}")
        result["ablations"][name] = {
            "best_of_eight": generation(rows, [70, 100, 200, 300]),
            "direct_codesign": success([number(r["codesign_scrmsd"]) for r in rows]),
            "inverse_folding": inverse(inputs),
            "archived_summary": {
                "direct_codesign": archived,
                "clusters": len(clusters),
                "inverse_folding": inverse(archived_inputs, "summary_"),
                "changed_inverse_rmsd": sum(not math.isclose(number(r["scrmsd"]),
                    number(r["summary_scrmsd"]), abs_tol=1e-8) for r in archived_inputs),
            },
        }
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, sort_keys=True))
