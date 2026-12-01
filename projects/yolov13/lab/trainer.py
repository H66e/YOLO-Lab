# SPDX-License-Identifier: AGPL-3.0-only
# Adapted from the pinned Ultralytics/iMoonLab DetectionTrainer and build_dataloader.
"""Single-GPU trainer that propagates experiment seeds to sampling and workers."""
import os
import torch
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.data.utils import PIN_MEMORY
from ultralytics.models.yolo.detect.train import DetectionTrainer


def seeded_loader(dataset,batch,workers,shuffle,seed):
    generator=torch.Generator().manual_seed(6148914691236517205+int(seed))
    return InfiniteDataLoader(dataset=dataset,batch_size=min(batch,len(dataset)),shuffle=shuffle,
                              num_workers=min((os.cpu_count() or 1)//max(torch.cuda.device_count(),1),workers),
                              pin_memory=PIN_MEMORY,collate_fn=getattr(dataset,'collate_fn',None),
                              worker_init_fn=seed_worker,generator=generator)


class SeededDetectionTrainer(DetectionTrainer):
    def get_dataloader(self,dataset_path,batch_size=16,rank=-1,mode='train'):
        if rank not in (-1,0) or torch.distributed.is_initialized():
            raise ValueError('This experiment wrapper supports a single process/GPU only')
        if mode not in ('train','val'):
            raise ValueError(mode)
        dataset=self.build_dataset(dataset_path,mode,batch_size)
        shuffle=mode=='train' and not getattr(dataset,'rect',False)
        workers=self.args.workers if mode=='train' else 2*self.args.workers
        return seeded_loader(dataset,batch_size,workers,shuffle,self.args.seed+(0 if mode=='train' else 1000000))
