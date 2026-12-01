import random
import numpy as np
import torch
from lab.trainer import seeded_loader


class RandomDataset(torch.utils.data.Dataset):
    def __len__(self): return 16
    def __getitem__(self,index): return (index,float(np.random.random()),random.random())


def snapshot(seed):
    loader=seeded_loader(RandomDataset(),4,2,True,seed)
    try:
        batches=[torch.stack([t.double() for t in batch],dim=1) for batch in loader]
    finally:
        loader.iterator._shutdown_workers()
        del loader
    return torch.cat(batches)


def test_seed_controls_both_shuffle_and_worker_randomness():
    a,b,c=snapshot(42),snapshot(42),snapshot(43)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert not torch.equal(a[:,0],c[:,0])
    assert not torch.equal(a[:,1:],c[:,1:])
