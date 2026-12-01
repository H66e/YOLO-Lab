import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import torch
import ultralytics
from ultralytics.nn.modules import block

ROOT = Path(__file__).resolve().parents[1]

def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()

if __name__ == '__main__':
    report = {
        'recorded_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'python': platform.python_version(), 'platform': platform.platform(),
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'cuda_available': torch.cuda.is_available(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        'gpu_capability': list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        'ultralytics_version': ultralytics.__version__,
        'ultralytics_source': str(Path(ultralytics.__file__).resolve().relative_to(ROOT)),
        'upstream_commit': git('-C', 'third_party/yolov13', 'rev-parse', 'HEAD'),
        'lab_commit_at_capture': git('rev-parse', 'HEAD'),
        'flash_attention_installed': block.USE_FLASH_ATTN,
        'attention_backend': 'flash_attn' if block.USE_FLASH_ATTN else 'upstream explicit matmul-softmax fallback',
        'packages': {x.metadata['Name']: x.version for x in importlib.metadata.distributions()},
    }
    path = ROOT / 'artifacts/environment.json'
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'packages'}, indent=2))
