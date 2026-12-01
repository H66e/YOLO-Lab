"""Generate summary tables/figures from saved evidence, never enter measurements by hand."""
import csv
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiment_utils import ROOT, OUT, write_json, sha

LABELS={'scratch':'Scratch', 'pretrained':'Pretrained lr=1e-2', 'scratch_no_fullpad':'Scratch, FullPAD off',
        'pretrained_lr1e3':'Pretrained lr=1e-3', 'pretrained_lr1e4':'Pretrained lr=1e-4'}


def load_metrics(name):
    return json.loads((OUT/'evaluations'/name/'metrics.json').read_text())


def main():
    config=json.loads((ROOT/'configs/stage34.json').read_text())
    variants=config['variants']+list(json.loads((ROOT/'configs/stage34-followup.json').read_text())['variants'])
    rows=[]
    curves={}
    checkpoints=[]
    for variant in variants:
        curves[variant]=[]
        for seed in config['seeds']:
            name=f'{variant}_seed{seed}'
            folder=OUT/'training'/name
            run=json.loads((folder/'run.json').read_text())
            with (folder/'results.csv').open() as f:
                curve=list(csv.DictReader(f))
            assert len(curve)==30 and run['status']=='completed'
            numeric=np.array([[float(v) for v in row.values()] for row in curve])
            assert np.isfinite(numeric).all()
            dev=load_metrics(name+'_dev320')['coco']
            report=load_metrics(name+'_report320')['coco']
            rows.append({'variant':variant,'seed':seed,'best_dev_epoch':run['best_dev_epoch'],
                         'dev_AP':dev['AP']*100,'report_AP':report['AP']*100,'report_AP50':report['AP50']*100,
                         'train_box_first':float(curve[0]['train/box_loss']),'train_box_last':float(curve[-1]['train/box_loss']),
                         'train_cls_first':float(curve[0]['train/cls_loss']),'train_cls_last':float(curve[-1]['train/cls_loss'])})
            curves[variant].append(curve)
            path=ROOT/run['best_checkpoint']
            checkpoints.append({'name':name+'.pt','source_path':run['best_checkpoint'],
                                'size_bytes':path.stat().st_size,'sha256':sha(path),
                                'url':'https://github.com/H66e/YOLOv13-Lab/releases/download/v0.2.0-stage34/'+name+'.pt'})
    with (OUT/'training-results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    aggregated={}
    for variant in variants:
        records=[r for r in rows if r['variant']==variant]
        aggregated[variant]={}
        for metric in ['dev_AP','report_AP','report_AP50']:
            values=[r[metric] for r in records]
            aggregated[variant][metric]={'mean':statistics.mean(values),'sample_std':statistics.stdev(values),'values':values}
    pairing=[]
    for seed in config['seeds']:
        a=json.loads((OUT/'training'/f'scratch_seed{seed}'/'run.json').read_text())
        b=json.loads((OUT/'training'/f'scratch_no_fullpad_seed{seed}'/'run.json').read_text())
        assert a['initial_state_sha256']==b['initial_state_sha256']
        history=json.loads((OUT/'training'/f'scratch_no_fullpad_seed{seed}'/'gate-history.json').read_text())
        assert all(all(v==0 for v in row['gates'].values()) for row in history)
        scores={r['variant']:r['report_AP'] for r in rows if r['seed']==seed}
        pairing.append({'seed':seed,'identical_initial_state':True,'all_ablated_gates_remained_zero':True,
                        'full_minus_off_report_AP_pp':scores['scratch']-scores['scratch_no_fullpad']})
    result={'training_epochs_per_run':30,'training_runs':len(rows),'training_images':128,'development_images':64,'report_images':128,
            'unit':'AP in percentage points; sample_std uses ddof=1 across 3 seeds',
            'official_320':{'dev':load_metrics('official_dev320')['coco'],'report':load_metrics('official_report320')['coco']},
            'aggregated':aggregated,'paired_ablation':pairing}
    write_json(OUT/'training-summary.json',result)
    write_json(OUT/'checkpoint-manifest.json',checkpoints)
    figure_dir=OUT/'figures'; figure_dir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    for variant in variants:
        for ax,key,title,scale in zip(axes,['train/box_loss','train/cls_loss','metrics/mAP50-95(B)'],
                                      ['Training box loss','Training classification loss','Development AP50:95'],[1,1,100]):
            values=np.array([[float(r[key])*scale for r in curve] for curve in curves[variant]])
            mean,std=values.mean(axis=0),values.std(axis=0,ddof=1)
            x=np.arange(1,31)
            ax.plot(x,mean,label=LABELS[variant])
            ax.fill_between(x,mean-std,mean+std,alpha=.12)
            ax.set(title=title,xlabel='Epoch')
            ax.grid(alpha=.2)
    axes[2].set_ylabel('AP (%)')
    baseline_ap=100*load_metrics('official_dev320')['framework']['metrics/mAP50-95(B)']
    axes[2].axhline(baseline_ap,color='black',linestyle=':',linewidth=1)
    axes[2].text(2,baseline_ap-1.2,'Official, unchanged',fontsize=8)
    axes[2].set_ylim(top=baseline_ap+2)
    axes[0].legend(fontsize=8)
    fig.suptitle('30 epochs / 128 training images / 3 seeds; bands = sample standard deviation')
    fig.tight_layout()
    fig.savefig(figure_dir/'training-curves.png',dpi=180)
    plt.close(fig)
    decision=json.loads((OUT/'optimization-selection.json').read_text())
    perf=decision['development_and_timing']
    names=list(perf)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    labels=[n.replace('_','\n') for n in names]
    colors=['#6b7280','#3b82f6','#14b8a6','#f59e0b','#ef4444']
    med=[perf[n]['median_ms'] for n in names]
    errors=[np.std(perf[n]['round_median_ms'],ddof=1) for n in names]
    axes[0].bar(labels,med,color=colors,yerr=errors,capsize=4)
    axes[0].set(ylabel='Network forward latency (ms)',title='Batch 1 / 5 randomized rounds / 250 samples per condition')
    for i,v in enumerate(med): axes[0].text(i,v+max(med)*.04,f'{v:.2f}',ha='center',fontsize=9)
    dev=[100*perf[n]['dev_AP'] for n in names]
    report=[100*load_metrics('opt_'+n+'_report')['coco']['AP'] for n in names]
    x=np.arange(len(names))
    axes[1].bar(x-.19,dev,.38,label='Development (64)')
    axes[1].bar(x+.19,report,.38,label='Report (128)')
    axes[1].set(xticks=x,xticklabels=labels,ylabel='COCO AP50:95 (%)',title='Same official weights; different runtime settings')
    axes[1].legend(loc='upper center',bbox_to_anchor=(0.5,1.01),ncol=2,fontsize=8)
    axes[1].set_ylim(0,62)
    for ax in axes: ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(figure_dir/'inference-tradeoffs.png',dpi=180); plt.close(fig)
    print(json.dumps(result,indent=2))
    print('Selected inference setting:',decision['selected'])


if __name__=='__main__':
    main()
