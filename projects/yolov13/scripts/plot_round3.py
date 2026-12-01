"""Rebuild scientific figures from round-3 saved measurements."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/round3'


def main():
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    rows=list(csv.DictReader((OUT/'overfit/results.csv').open()))
    epochs=[int(r['epoch']) for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for key,label in [('train/box_loss','Box'),('train/cls_loss','Classification'),('train/dfl_loss','DFL')]:
        axes[0].semilogy(epochs,[float(r[key]) for r in rows],label=label)
    axes[0].set(xlabel='Optimizer steps (one batch per epoch)',ylabel='Training loss',title='Loss alone does not establish memorization')
    axes[0].legend()
    for key,label in [('metrics/mAP50(B)','AP50'),('metrics/mAP50-95(B)','AP50:95')]:
        axes[1].plot(epochs,100*np.array([float(r[key]) for r in rows]),label=label)
    axes[1].axhline(95,color='C0',ls='--',alpha=.5,label='AP50 pass threshold')
    axes[1].axhline(70,color='C1',ls='--',alpha=.5,label='AP50:95 pass threshold')
    axes[1].set(xlabel='Optimizer steps',ylabel='Same-image AP (%)',ylim=(0,102),title='Final checkpoint fails the registered criterion')
    axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(figures/'overfit-curves.png',dpi=180);plt.close(fig)
    assignment=json.loads((OUT/'overfit-assignment/results.json').read_text())['modes'][1]['ground_truth']
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
    weights=[g['target_weight'] for g in assignment]
    labels=[g['image'][-7:-4]+' / '+g['class_name'] for g in assignment]
    ax.bar(range(len(weights)),weights,color=['#b94e48' if g['class_id'] in (2,24,30,77) else '#487c9b' for g in assignment])
    ax.set_yscale('log');ax.set_xticks(range(len(labels)),labels,rotation=65,ha='right',fontsize=8)
    ax.set(ylabel='Sum of assigned target scores (log scale)',title='Final-checkpoint assignment: weak supervision on four missed classes')
    ax.grid(axis='y',alpha=.2);fig.savefig(figures/'assignment-weights.png',dpi=180);plt.close(fig)
    paths=[OUT/'full-validation'/b/'metrics.json' for b in ['manual','sdpa']]
    if all(p.exists() for p in paths):
        reports=[json.loads(p.read_text()) for p in paths]
        keys=['AP','AP50','AP75','AP_small','AP_medium','AP_large']
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained');x=np.arange(len(keys))
        for i,r in enumerate(reports):
            ax.bar(x+(i-.5)*.34,[100*r['coco'][k] for k in keys],.34,label=r['backend'])
        ax.set_xticks(x,keys);ax.set(ylabel='COCO metric (%)',title='All 5000 val2017 images, official weights, 640 / FP32')
        ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(figures/'full-validation.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
