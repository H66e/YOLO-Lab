"""Fingerprint actual model/data/source/runtime inputs, never just their filenames."""
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from lab.evaluation_cache import file_sha256, fingerprint


def actual_dataset_identity(config_path,split,annotation):
    import yaml
    config=yaml.safe_load(Path(config_path).read_text())
    listing=Path(config[split])
    if not listing.is_absolute(): listing=Path(config['path'])/listing
    images=[]
    for line in listing.read_text().splitlines():
        if not line.strip():continue
        path=Path(line)
        if not path.is_absolute():path=listing.parent/path
        path=path.resolve()
        label=Path(str(path).replace('/images/','/labels/')).with_suffix('.txt')
        images.append({'name':path.name,'image_sha256':file_sha256(path),
                       'label_sha256':file_sha256(label) if label.exists() else None})
    # Absolute relocation does not alter the data identity; order and names do.
    return {'images':images,'annotation_sha256':file_sha256(annotation),'names':{str(k):v for k,v in enumerate(config['names'])} if isinstance(config['names'],list) else {str(k):v for k,v in config['names'].items()},
            'split':split,'count':len(images)}


def implementation_identity(extra_sources=()):
    paths=list((ROOT/'third_party/yolov13/ultralytics').rglob('*.py'))
    paths+=list((ROOT/'third_party/yolov13/ultralytics/cfg').rglob('*.yaml'))
    paths += [ROOT/'lab/attention.py',ROOT/'lab/evaluation_cache.py',Path(__file__),
              ROOT/'scripts/validate.py',ROOT/'scripts/experiment_utils.py']
    paths += [Path(p) for p in extra_sources]
    files={str(p.resolve().relative_to(ROOT)):file_sha256(p) for p in sorted(set(paths))}
    return {'upstream_commit':subprocess.check_output(['git','-C',str(ROOT/'third_party/yolov13'),'rev-parse','HEAD'],text=True).strip(),
            'source_tree_sha256':fingerprint(files)}


def runtime_identity():
    packages={name:importlib.metadata.version(name) for name in ['torch','torchvision','numpy','opencv-python','scipy','pycocotools','PyYAML']}
    return {'python':platform.python_version(),'packages':packages,'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip() if torch.cuda.is_available() else None,
            'threads':torch.get_num_threads(),'deterministic':torch.are_deterministic_algorithms_enabled(),
            'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32,
            'attention':attention_runtime_identity()}


def attention_runtime_identity():
    from ultralytics.nn.modules import block
    try:
        version=importlib.metadata.version('flash-attn')
    except importlib.metadata.PackageNotFoundError:
        version=None
    cuda=torch.backends.cuda
    return {'external_flash_attn_version':version,'upstream_flash_attn_enabled':bool(block.USE_FLASH_ATTN),
            'implementations':{'manual':'lab.attention.manual_forward: explicit matmul, input dtype',
                               'sdpa':'lab.attention.sdpa_forward: PyTorch dispatch'},
            'sdpa_enabled':{name:getattr(cuda,name)() for name in
                            ('flash_sdp_enabled','mem_efficient_sdp_enabled','math_sdp_enabled','cudnn_sdp_enabled')},
            'float32_matmul_precision':torch.get_float32_matmul_precision()}


def evaluation_descriptor(checkpoint,config_path,split,annotation,settings,extra_sources=()):
    from ultralytics.cfg import DEFAULT_CFG_DICT
    # Include upstream defaults as well as explicit overrides and metric protocol.
    return {'schema':2,'checkpoint_sha256':file_sha256(checkpoint),
            'dataset':actual_dataset_identity(config_path,split,annotation),
            'settings':settings,'upstream_defaults_sha256':fingerprint(DEFAULT_CFG_DICT),
            'implementation':implementation_identity(extra_sources),'runtime':runtime_identity(),
            'evaluator':'pycocotools COCOeval bbox, maxDets [1,10,100]'}


def clear_loader_caches(config_path, split):
    """Force new evaluation to read the bytes we hashed, not size-only upstream caches."""
    import yaml
    config=yaml.safe_load(Path(config_path).read_text())
    listing=Path(config[split])
    if not listing.is_absolute(): listing=Path(config['path'])/listing
    for line in listing.read_text().splitlines():
        if not line.strip(): continue
        path=Path(line)
        if not path.is_absolute(): path=listing.parent/path
        path=path.resolve()
        label=Path(str(path).replace('/images/','/labels/')).with_suffix('.txt')
        label.parent.with_suffix('.cache').unlink(missing_ok=True)
        path.with_suffix('.npy').unlink(missing_ok=True)
