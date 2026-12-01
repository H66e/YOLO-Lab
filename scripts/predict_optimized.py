"""Run the dev-selected SDPA/FP32 configuration on a user-provided image."""
import argparse
import sys
from pathlib import Path
import torch
from ultralytics import YOLO
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from lab.attention import attention_backend

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('--weights',default=str(ROOT/'weights/yolov13n.pt'))
    p.add_argument('--device',default='0')
    a=p.parse_args()
    torch.set_num_threads(4)
    with attention_backend('sdpa'):
        YOLO(a.weights).predict(a.source,imgsz=640,half=False,device=a.device,
                               conf=0.25,iou=0.7,save=True,
                               project=str(ROOT/'runs/optimized'),name='prediction',exist_ok=False)
