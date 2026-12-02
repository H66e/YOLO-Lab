# Reference-guided nuclei segmentation on PanNuke

This study combines a box prompt encoded by YOLOE's SAVPE with the YOLOv13 HyperACE block. A query consists of a held-out histology tile and one or three reference boxes from other tiles. The output is an instance mask and count for each nucleus the model assigns to the requested type.

The [prespecified protocol](PROTOCOL.md) fixes the subset, comparisons, seeds and acceptance rule. The [study implementation](experiment.py) trains the unfused YOLOE segmentation head. [The adapter](model.py) runs the pinned upstream HyperACE on the three scales immediately before that head.

## Reproduction

From the repository root, initialize both upstream submodules and set up the YOLOE environment and open `yoloe-v8s-seg.pt` checkpoint as described in the [YOLOE reproduction](../../projects/yoloe/README.md). The commands below create a small study environment that uses those installed packages. Run the heredoc from the study directory.

```bash
cd research/pannuke-fusion
../../projects/yoloe/.venv/bin/python -m venv .venv
.venv/bin/python - <<'PYENV'
from pathlib import Path
import site
import sys
version = f"python{sys.version_info.major}.{sys.version_info.minor}"
base = (Path("../../projects/yoloe/.venv/lib") / version / "site-packages").resolve(strict=True)
(Path(site.getsitepackages()[0]) / "yoloe-base.pth").write_text(f"import site; site.addsitedir({str(base)!r})\n")
PYENV
.venv/bin/python -m pip install pyarrow==18.1.0
.venv/bin/python prepare.py
.venv/bin/python experiment.py smoke
.venv/bin/python experiment.py fit
.venv/bin/python experiment.py fit --lower-lr
.venv/bin/python experiment.py test
.venv/bin/python experiment.py test --lower-lr
.venv/bin/python score.py --from-predictions
.venv/bin/python score.py --from-predictions --lower-lr
.venv/bin/python figure.py
```

The three checksummed Parquet inputs total 833 MB. The runner caches features in CPU memory, fits on CUDA and keeps checkpoints under the ignored `runs/` directory. `score.py` with no arguments aggregates the committed per-tile statistics without loading a checkpoint or downloading the dataset. To match masks again from the prediction streams, prepare the tiles first and use `--from-predictions`.

## Dataset credit

The tiles and annotations originate from Gamper et al., *PanNuke: An Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and Classification* (2019), and Gamper et al., *PanNuke Dataset Extension, Insights and Baselines* (2020). The source is for noncommercial research under CC BY-NC-SA 4.0. This repository records fold row indices and selected labels and distributes model predictions. Original H&E tiles are downloaded locally. PanNuke-derived study data are offered under the same license. [Dataset and usage terms](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) · [2019 paper](https://doi.org/10.1007/978-3-030-23937-4_2) · [2020 paper](https://arxiv.org/abs/2003.10778) · [RationAI conversion](https://huggingface.co/datasets/RationAI/PanNuke/tree/1f498f7bd6a85ef5f204c592b41ac881eab61005)
