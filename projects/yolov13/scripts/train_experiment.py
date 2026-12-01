"""One preregistered training run, with auditable initialization and gate states."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import init_seeds
from ultralytics.nn.modules.block import FullPAD_Tunnel
from experiment_utils import ROOT, OUT, now, sha, write_json, verify_data
sys.path.insert(0,str(ROOT))
from lab.trainer import SeededDetectionTrainer


def state_hash(model):
    h = hashlib.sha256()
    for name,tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main(variant,seed):
    config=json.loads((ROOT/'configs/stage34.json').read_text())
    followup = json.loads((ROOT/'configs/stage34-followup.json').read_text())
    assert variant in config['variants'] + list(followup['variants']) and seed in config['seeds']
    pretrained = variant.startswith('pretrained')
    verify_data()
    torch.set_num_threads(4)
    init_seeds(seed, deterministic=True)
    name=f'{variant}_seed{seed}'
    folder=OUT/'training'/name
    folder.mkdir(parents=True,exist_ok=False)
    checkpoint=ROOT/'weights/yolov13n.pt'
    if pretrained:
        assert sha(checkpoint)=='6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7'
    model=YOLO(str(checkpoint) if pretrained else 'yolov13n.yaml')
    record={'name':name,'variant':variant,'seed':seed,'status':'running','started_at':now(),
            'protocol_sha256':sha(ROOT/'configs/stage34.json'),
            'followup_protocol_sha256':sha(ROOT/'configs/stage34-followup.json') if variant in followup['variants'] else None,
            'script_sha256':sha(__file__),'dataset_manifest_sha256':sha(OUT/'data-manifest.json')}
    write_json(folder/'run.json',record)
    history=[]
    def start(trainer):
        record['initial_state_sha256']=state_hash(trainer.model)
        record['torch_initial_seed']=torch.initial_seed()
        record['train_loader_generator_seed']=trainer.train_loader.generator.initial_seed()
        record['trainer_source_sha256']=sha(ROOT/'lab/trainer.py')
        assert record['train_loader_generator_seed']==6148914691236517205+seed
        record['train_images']=len(trainer.train_loader.dataset)
        record['dev_images']=len(trainer.test_loader.dataset)
        record['batches_per_epoch']=len(trainer.train_loader)
        record['gate_requires_grad']={n:m.gate.requires_grad for n,m in trainer.model.named_modules() if isinstance(m,FullPAD_Tunnel)}
        if variant=='scratch_no_fullpad':
            assert len(record['gate_requires_grad'])==7 and not any(record['gate_requires_grad'].values())
            assert all(m.gate.item()==0 for m in trainer.model.modules() if isinstance(m,FullPAD_Tunnel))
        write_json(folder/'run.json',record)
    def epoch(trainer):
        # Upstream also invokes on_fit_epoch_end once after final best-checkpoint validation.
        if len(history)>=trainer.epoch+1:
            return
        gates={n:float(m.gate.detach()) for n,m in trainer.model.named_modules() if isinstance(m,FullPAD_Tunnel)}
        if variant=='scratch_no_fullpad':
            assert all(v==0 for v in gates.values())
        if trainer.best_fitness == trainer.fitness:
            record['best_dev_epoch'] = trainer.epoch + 1
            record['best_dev_fitness'] = float(trainer.fitness)
        history.append({'epoch':trainer.epoch+1,'gates':gates})
        write_json(folder/'gate-history.json',history)
    model.add_callback('on_pretrain_routine_end',start)
    model.add_callback('on_fit_epoch_end',epoch)
    args={**config['train'], **followup['variants'].get(variant, {}), 'data':str(ROOT/'data/stage34/dataset.yaml'),
          'seed':seed,'project':str(ROOT/'runs/stage34_train'),'name':name,'exist_ok':False,
          'freeze':config['fullpad_layers'] if variant=='scratch_no_fullpad' else None}
    model.train(trainer=SeededDetectionTrainer,**args)
    trainer=model.trainer
    shutil.copy2(trainer.csv,folder/'results.csv')
    shutil.copy2(trainer.save_dir/'args.yaml',folder/'args.yaml')
    record.update({'status':'completed','finished_at':now(), 'epochs_completed':trainer.epoch+1,
                   'best_checkpoint':str(trainer.best.relative_to(ROOT)),
                   'best_checkpoint_sha256':sha(trainer.best),'last_checkpoint_sha256':sha(trainer.last),
                   'initialization':'official COCO pretrained' if pretrained else 'random',
                   'best_selection':'development framework AP50:95',
                   'gate_history_epochs':len(history)})
    assert record['epochs_completed']==config['train']['epochs']
    write_json(folder/'run.json',record)
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--variant',required=True)
    p.add_argument('--seed',type=int,required=True)
    a=p.parse_args()
    main(a.variant,a.seed)
