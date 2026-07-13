import pytest
import torch

from data.conditioning import (
    exposed_hotspot_mask,
    hotspot_mask_from_positions,
    interface_hotspot_mask,
)


def test_interface_hotspots_are_derived_from_complex_geometry():
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 2.0, 0.0],
        ]
    )

    mask = interface_hotspot_mask(
        coords,
        receptor_len=4,
        distance_threshold=3.0,
        max_hotspots=8,
    )

    assert mask.tolist() == [1, 0, 1, 0, 0, 0]


def test_interface_hotspots_keep_closest_residue_as_fallback():
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
        ]
    )

    mask = interface_hotspot_mask(
        coords,
        receptor_len=2,
        distance_threshold=1.0,
    )

    assert mask.tolist() == [0, 1, 0]


def test_explicit_hotspots_use_one_based_receptor_positions():
    mask = hotspot_mask_from_positions(
        [1, 3, 3],
        total_len=6,
        receptor_len=4,
    )

    assert mask.tolist() == [1, 0, 1, 0, 0, 0]

    with pytest.raises(ValueError, match='one-based'):
        hotspot_mask_from_positions([0], total_len=6, receptor_len=4)


def test_automatic_hotspots_are_selected_from_exposed_candidates():
    coords = torch.tensor(
        [
            [-10.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
        ]
    )
    generator = torch.Generator().manual_seed(7)

    mask = exposed_hotspot_mask(
        coords,
        num_hotspots=1,
        exposed_fraction=0.5,
        generator=generator,
    )

    selected = torch.nonzero(mask, as_tuple=False).flatten().tolist()
    assert len(selected) == 1
    assert selected[0] in {0, 3}
