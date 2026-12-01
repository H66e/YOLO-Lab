"""Inference sensitivity only; this is not a retrained architecture ablation."""
import argparse
import torch
from experiment_utils import ROOT,OUT,evaluate
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--refresh-cache",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    for split in ('dev','report'):
        name='official_fullpad_off_'+split+'640'
        evaluate(ROOT/'weights/yolov13n.pt',split,name,imgsz=640,gates_off=True,refresh=args.refresh_cache)
