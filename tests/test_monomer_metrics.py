import json
import pytest

from scripts.monomer_metrics import ROOT, best_of_eight, success, summarize


def test_best_of_eight_and_strict_cutoff():
    row = {f"scrmsd_{i}": "2.5" for i in range(1, 9)}
    row["scrmsd_8"] = "1.99"
    assert success([best_of_eight(row), 2.0]) == {"passed": 1, "n": 2, "percent": 50.0}
    row["scrmsd_2"] = "nan"
    with pytest.raises(ValueError):
        best_of_eight(row)
    del row["scrmsd_2"]
    with pytest.raises(KeyError):
        best_of_eight(row)


def test_metrics_match_per_sample_records_and_preserve_denominators():
    summary = summarize()
    assert summary == json.loads((ROOT / "summary.json").read_text())
    main = summary["benchmark"]["ChordFlow"]
    assert main["overall"]["passed"] == 499
    assert main["by_length"]["500"]["median_min_scrmsd"] == 0.697
    for name, count in [("monomer", 398), ("monomer_ipa", 392), ("monomer_mlp", 399)]:
        row = summary["ablations"][name]
        assert row["best_of_eight"]["overall"]["passed"] == count
        assert row["inverse_folding"]["n"] == 449
    archived = summary["ablations"]["monomer_ipa"]["archived_summary"]
    assert archived["direct_codesign"]["n"] == 389
    assert archived["clusters"] == 131
