import copy
import pytest
import torch
from ultralytics.nn.modules.block import AAttn
from lab.attention import attention_backend, sdpa_forward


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
