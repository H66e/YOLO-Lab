"""Tests of paper-derived invariants, not detection accuracy claims."""
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import AdaHyperedgeGen, AdaHGConv, FullPAD_Tunnel, HyperACE


def test_participation_is_normalized_over_nodes():
    torch.manual_seed(42)
    generator = AdaHyperedgeGen(32, 4, num_heads=2, dropout=0).eval()
    x = torch.randn(2, 20, 32, requires_grad=True)
    a = generator(x)
    assert a.shape == (2, 20, 4)
    torch.testing.assert_close(a.sum(dim=1), torch.ones(2, 4))
    assert torch.all(a >= 0)
    (a * torch.arange(20).view(1, 20, 1)).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    grad = generator.prototype_base.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_hypergraph_is_node_permutation_equivariant():
    torch.manual_seed(42)
    layer = AdaHGConv(32, 4, num_heads=2, dropout=0).eval()
    x = torch.randn(2, 20, 32)
    perm = torch.randperm(20)
    torch.testing.assert_close(layer(x[:, perm]), layer(x)[:, perm], atol=1e-6, rtol=1e-5)


def test_zero_gate_blocks_branch_but_not_gate_gradient():
    gate = FullPAD_Tunnel()
    x = torch.ones(1, 4, 2, 2, requires_grad=True)
    h = torch.full_like(x, 2., requires_grad=True)
    y = gate([x, h])
    torch.testing.assert_close(y, x)
    y.sum().backward()
    assert gate.gate.grad.item() == 32.
    torch.testing.assert_close(h.grad, torch.zeros_like(h))
    with torch.no_grad():
        gate.gate.fill_(0.5)
    h.grad.zero_()
    gate([x, h]).sum().backward()
    torch.testing.assert_close(h.grad, torch.full_like(h, 0.5))


def test_hyperace_multiscale_shape_and_backward():
    torch.manual_seed(42)
    layer = HyperACE(64, 128, n=1, num_hyperedges=4)
    xs = [torch.randn(2, c, n, n, requires_grad=True) for c, n in [(64, 16), (64, 8), (128, 4)]]
    y = layer(xs)
    assert y.shape == (2, 128, 8, 8)
    y.square().mean().backward()
    for x in xs:
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_nano_structure_and_detection_scales():
    torch.manual_seed(42)
    model = YOLO('yolov13n.yaml').model.eval()
    generators = [m for m in model.modules() if isinstance(m, AdaHyperedgeGen)]
    gates = [m for m in model.modules() if isinstance(m, FullPAD_Tunnel)]
    assert len(generators) == 2
    assert {m.num_hyperedges for m in generators} == {4}
    assert len(gates) == 7
    assert model.stride.tolist() == [8., 16., 32.]
    with torch.no_grad():
        prediction, raw = model(torch.zeros(1, 3, 256, 256))
    assert prediction.shape == (1, 84, 1344)
    assert [list(x.shape[-2:]) for x in raw] == [[32, 32], [16, 16], [8, 8]]
    assert torch.isfinite(prediction).all()
