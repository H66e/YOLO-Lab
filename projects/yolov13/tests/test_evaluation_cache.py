import gzip
import hashlib
import json
import pytest
from lab.evaluation_cache import begin_cache,finish_cache,load_cache,CacheMismatchError,fingerprint


def completed(tmp_path):
    folder=tmp_path/'run'
    desc={'weights':'a','images':'b','labels':'c','annotation':'d','config':{'half':False},'source':'e','runtime':'f'}
    assert begin_cache(folder,desc) is None
    raw=b'[]'
    (folder/'predictions.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    result={'AP':.4,'prediction_sha256':hashlib.sha256(raw).hexdigest()}
    finish_cache(folder,desc,result)
    return folder,desc,result


def test_reuse_is_content_verified_and_order_independent(tmp_path):
    folder,desc,result=completed(tmp_path)
    assert load_cache(folder,dict(reversed(list(desc.items()))))==result
    assert begin_cache(folder,desc)==result


@pytest.mark.parametrize('field',['weights','images','labels','annotation','config','source','runtime'])
def test_changed_input_rejected(tmp_path,field):
    folder,desc,_=completed(tmp_path)
    changed={**desc,field:'changed'}
    with pytest.raises(CacheMismatchError): load_cache(folder,changed)


@pytest.mark.parametrize('payload',['metrics.json','predictions.json.gz'])
def test_tampered_output_rejected(tmp_path,payload):
    folder,desc,_=completed(tmp_path)
    (folder/payload).write_bytes(b'altered')
    with pytest.raises(CacheMismatchError):load_cache(folder,desc)


def test_partial_and_legacy_results_never_hit(tmp_path):
    folder=tmp_path/'partial';desc={'weights':'a'}
    begin_cache(folder,desc)
    with pytest.raises(CacheMismatchError):load_cache(folder,desc)
    legacy=tmp_path/'legacy';legacy.mkdir();(legacy/'metrics.json').write_text('{}')
    with pytest.raises(CacheMismatchError):load_cache(legacy,desc)


def test_refresh_archives_without_overwriting(tmp_path):
    folder,desc,result=completed(tmp_path)
    changed={**desc,'weights':'new'}
    assert begin_cache(folder,changed,refresh=True) is None
    archive=list((tmp_path/'archive').iterdir())
    assert len(archive)==1 and load_cache(archive[0],desc)==result
    with pytest.raises(CacheMismatchError):load_cache(folder,changed)
