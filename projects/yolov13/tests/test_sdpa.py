import copy
import pytest
import torch
from ultralytics.nn.modules.block import AAttn
from lab.attention import attention_backend, sdpa_forward, manual_forward


@pytest.mark.parametrize('area', [1, 4])
def test_sdpa_matches_outputs_and_gradients(area):
    torch.manual_seed(13)
    original = AAttn(64, 2, area=area).double().eval()
    optimized = copy.deepcopy(original)
    x = torch.randn(2, 64, 8, 8, dtype=torch.double, requires_grad=True)
    z = x.detach().clone().requires_grad_(True)
    a, b = original(x), sdpa_forward(optimized, z)
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-8)
    a.square().mean().backward()
    b.square().mean().backward()
    torch.testing.assert_close(x.grad, z.grad, atol=1e-10, rtol=1e-8)
    for p, q in zip(original.parameters(), optimized.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-8)


def test_backend_restores_after_exception():
    original = AAttn.forward
    with pytest.raises(RuntimeError):
        with attention_backend('sdpa'):
            assert AAttn.forward is sdpa_forward
            raise RuntimeError('test cleanup')
    assert AAttn.forward is original


@pytest.mark.parametrize('area', [1, 4])
def test_manual_preserves_upstream_fallback_outputs_and_gradients(area):
    torch.manual_seed(13)
    upstream = AAttn(64, 2, area=area).double().eval()
    explicit = copy.deepcopy(upstream)
    x = torch.randn(2, 64, 8, 8, dtype=torch.double, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    a, b = upstream(x), manual_forward(explicit, y)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    a.sum().backward(); b.sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
    for p, q in zip(upstream.parameters(), explicit.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)


def test_nested_manual_overrides_sdpa_and_optional_flash_flag(monkeypatch):
    from ultralytics.nn.modules import block
    original = AAttn.forward
    monkeypatch.setattr(block, 'USE_FLASH_ATTN', True)
    with attention_backend('sdpa'):
        with attention_backend('manual'):
            assert AAttn.forward is manual_forward
        assert AAttn.forward is sdpa_forward
    assert AAttn.forward is original
