"""Regression tests for padding, geometric invariance and checkpoint names."""
import torch
from model.gsd import GeometryConditionedSequenceDecoder, ProteinFeatures


def inputs(batch=2, length=7):
    torch.manual_seed(17)
    return [torch.randn(batch, length, 16), torch.randn(batch, length, 4, 3),
            torch.ones(batch, length), torch.arange(length).repeat(batch, 1),
            torch.zeros(batch, length, dtype=torch.long), torch.zeros(batch, length)]


def test_gsd_architecture_parameters():
    model = GeometryConditionedSequenceDecoder(16, 8)
    assert len(model.refinement_gnn.layers) == 39  # 10 blocks, 9 edge updates
    assert model.geometry_feature_extractor.edge_embedding.in_features == 419
    assert model.classification_head[-1].out_features == 21


def test_padded_batch_matches_individual_graphs_and_backpropagates():
    args = inputs()
    args[2][0, 4:] = 0
    args[1].requires_grad_(True)
    model = GeometryConditionedSequenceDecoder(16, 8).eval()
    output = model(*args)
    assert output.shape == (2, 7, 21)
    assert torch.equal(output[0, 4:], torch.zeros(3, 21))
    for i, length in enumerate([4, 7]):
        single = model(*(a[i:i+1, :length] for a in args))
        torch.testing.assert_close(output[i:i+1, :length], single, atol=1e-6, rtol=1e-5)
    output.square().sum().backward()
    assert torch.isfinite(args[1].grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_gsd_logits_invariant_under_rotation_and_translation():
    args = inputs()
    model = GeometryConditionedSequenceDecoder(16, 8).eval()
    rotation = torch.linalg.qr(torch.randn(3, 3))[0]
    rotation[:, -1] *= torch.linalg.det(rotation)
    with torch.no_grad():
        expected = model(*args)
        args[1] = args[1] @ rotation + torch.tensor([5., -2., 8.])
        actual = model(*args)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_boundary_features_follow_generation_mask():
    features = ProteinFeatures(8)
    mask = torch.tensor([[0., 1.]])
    neighbours = torch.tensor([[[0, 1], [0, 1]]])
    expected = torch.tensor([[[[1., 0., 0.], [0., 1., 0.]],
                              [[0., 1., 0.], [0., 0., 1.]]]])
    torch.testing.assert_close(features._create_boundary_features(mask, neighbours), expected)
