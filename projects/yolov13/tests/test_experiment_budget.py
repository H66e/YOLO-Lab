import json
import sys
import pytest
from scripts import run_round4_a as budget


def configured(tmp_path,monkeypatch,seconds=14400):
    (tmp_path/'configs').mkdir()
    limits={'gpu_process_seconds':seconds,'managed_output_bytes':800000000,'total_incremental_disk_limit_bytes':1000000000}
    (tmp_path/'configs/round4-a.json').write_text(json.dumps({'budget':limits}))
    out=tmp_path/'output'
    monkeypatch.setattr(budget,'ROOT',tmp_path)
    monkeypatch.setattr(budget,'OUT',out)
    monkeypatch.setattr(budget,'MANAGED',[out])
    return out


def test_failed_job_is_charged_and_cannot_be_overwritten(tmp_path,monkeypatch):
    out=configured(tmp_path,monkeypatch)
    with pytest.raises(SystemExit):
        budget.run('failed',[sys.executable,'-c','raise SystemExit(3)'])
    ledger=json.loads((out/'budget.json').read_text())
    assert ledger['jobs'][0]['status']=='failed'
    assert ledger['gpu_process_seconds_used']>0
    assert ledger['jobs'][0]['returncode']==3
    with pytest.raises(ValueError,match='previous budget records'):
        budget.run('failed',[sys.executable,'-c','pass'])


def test_exhausted_budget_does_not_start_child(tmp_path,monkeypatch):
    configured(tmp_path,monkeypatch,seconds=0)
    with pytest.raises(RuntimeError,match='exhausted'):
        budget.run('forbidden',[sys.executable,'-c',"open('must-not-exist','w').close()"])
    assert not (tmp_path/'must-not-exist').exists()


def test_unclosed_previous_job_requires_accounting(tmp_path,monkeypatch):
    out=configured(tmp_path,monkeypatch);out.mkdir()
    (out/'budget.json').write_text(json.dumps({'jobs':[{'status':'running'}]}))
    with pytest.raises(RuntimeError,match='Unclosed job'):
        budget.run('next',[sys.executable,'-c','pass'])
