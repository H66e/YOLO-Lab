"""Inspect the constructed Nano and its official checkpoint, without training."""
import copy
import hashlib
import json
from pathlib import Path
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import AdaHyperedgeGen, FullPAD_Tunnel
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.manual_seed(42)
    weights = ROOT / 'weights/yolov13n.pt'
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == '6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7'
    net = YOLO(weights).model.float().eval()
    params = sum(p.numel() for p in net.parameters())
    flops = get_flops(net, imgsz=640)
    fused = copy.deepcopy(net).fuse(verbose=False)
    fused_params = sum(p.numel() for p in fused.parameters())
    fused_flops = get_flops(fused, imgsz=640)
    net = net.cuda()
    with torch.inference_mode():
        pred, raw = net(torch.zeros(1, 3, 640, 640, device='cuda'))
    assert tuple(pred.shape) == (1, 84, 8400)
    assert torch.isfinite(pred).all()
    report = {'input': [1, 3, 640, 640], 'prediction': list(pred.shape),
              'raw_outputs': [list(t.shape) for t in raw],
              'parameters': params, 'gflops_at_640_thop': flops,
              'fused_parameters': fused_params, 'fused_gflops_at_640_thop': fused_flops,
              'hyperedges_per_generator': [m.num_hyperedges for m in net.modules() if isinstance(m, AdaHyperedgeGen)],
              'pretrained_fullpad_gates': {n: float(m.gate.detach().cpu()) for n, m in net.named_modules() if isinstance(m, FullPAD_Tunnel)},
              'device': torch.cuda.get_device_name(0), 'finite_output': True,
              'note': 'Shape/GFLOPs checks are not an accuracy or training reproduction.'}
    (ROOT / 'artifacts/model-inspection.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
