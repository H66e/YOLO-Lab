import json
from pathlib import Path
import pytest
from scripts.evaluation_identity import actual_dataset_identity,clear_loader_caches
from lab.evaluation_cache import fingerprint


@pytest.mark.parametrize('changed', ['package', 'upstream_flag', 'sdpa_flag'])
def test_attention_runtime_changes_invalidate_fingerprint(monkeypatch, changed):
    import importlib.metadata
    import torch
    from ultralytics.nn.modules import block
    from scripts.evaluation_identity import attention_runtime_identity
    before=attention_runtime_identity()
    if changed=='package':
        monkeypatch.setattr(importlib.metadata,'version',lambda name:'test-installed-version')
    elif changed=='upstream_flag':
        monkeypatch.setattr(block,'USE_FLASH_ATTN',not block.USE_FLASH_ATTN)
    else:
        monkeypatch.setattr(torch.backends.cuda,'math_sdp_enabled',lambda:not before['sdpa_enabled']['math_sdp_enabled'])
    assert fingerprint(before)!=fingerprint(attention_runtime_identity())


def dataset(tmp_path):
    images=tmp_path/'images'/'val';images.mkdir(parents=True)
    labels=tmp_path/'labels'/'val';labels.mkdir(parents=True)
    image=images/'001.jpg';image.write_bytes(b'image-original')
    label=labels/'001.txt';label.write_text('0 .5 .5 .1 .1\n')
    annotation=tmp_path/'annotation.json';annotation.write_text('{}')
    listing=tmp_path/'val.txt';listing.write_text(str(image)+'\n')
    config=tmp_path/'dataset.yaml';config.write_text(json.dumps({'path':str(tmp_path),'val':str(listing),'names':{'0':'a'}}))
    return config,annotation,image,label


@pytest.mark.parametrize('changed',['image','label','annotation'])
def test_actual_bytes_invalidate_identity_even_with_unchanged_names_and_sizes(tmp_path,changed):
    config,annotation,image,label=dataset(tmp_path)
    before=actual_dataset_identity(config,'val',annotation)
    path={'image':image,'label':label,'annotation':annotation}[changed]
    raw=path.read_bytes();path.write_bytes(bytes([raw[0]^1])+raw[1:])
    assert fingerprint(before)!=fingerprint(actual_dataset_identity(config,'val',annotation))


@pytest.mark.parametrize("names",["[a]","{0: a}",'{"0": a}'])
def test_yaml_integer_class_keys_survive_cache_json_roundtrip(tmp_path,names):
    config,annotation,_,_=dataset(tmp_path)
    original=json.loads(config.read_text())
    config.write_text(f"path: {original['path']}\nval: {original['val']}\nnames: {names}\n")
    identity=actual_dataset_identity(config,'val',annotation)
    assert json.loads(json.dumps(identity))==identity
    assert identity['names']=={'0':'a'}


def test_loader_cache_invalidation_preserves_source_data(tmp_path):
    config,annotation,image,label=dataset(tmp_path)
    stale_label=label.parent.with_suffix('.cache');stale_label.write_bytes(b'stale')
    stale_image=image.with_suffix('.npy');stale_image.write_bytes(b'stale')
    before=actual_dataset_identity(config,'val',annotation)
    clear_loader_caches(config,'val')
    assert not stale_label.exists() and not stale_image.exists()
    assert actual_dataset_identity(config,'val',annotation)==before
