"""Inference sensitivity only; this is not a retrained architecture ablation."""
import torch
from experiment_utils import ROOT,OUT,evaluate
if __name__=='__main__':
    torch.set_num_threads(4)
    for split in ('dev','report'):
        name='official_fullpad_off_'+split+'640'
        if not (OUT/'evaluations'/name/'metrics.json').exists():
            evaluate(ROOT/'weights/yolov13n.pt',split,name,imgsz=640,gates_off=True)
