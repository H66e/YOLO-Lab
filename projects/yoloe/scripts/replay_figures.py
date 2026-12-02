"""Regenerate all published YOLOE figures from archived data and verify their bytes."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch_assets import ROOT, digest


def verify(annotations):
    annotations = annotations.resolve()
    with TemporaryDirectory(prefix="yoloe-figures-") as tmp:
        out = Path(tmp)
        checks = {
            "artifacts/coco-transfer5000/size-ap.png": [
                "evaluate_plot.py",
                "--run",
                "artifacts/coco-transfer5000",
                "--output",
                out / "size-ap.png",
            ],
            "artifacts/prompts/class-ap.png": [
                "compare_prompts.py",
                "--annotations",
                annotations,
                "--out",
                "artifacts/prompts",
                "--replay",
                "--figure",
                out / "class-ap.png",
            ],
            "artifacts/prompt-banks/paired-ap.png": [
                "prompt_bank_score.py",
                "--plot-saved",
                "artifacts/prompt-banks/metrics.json",
                "--figure",
                out / "paired-ap.png",
            ],
            "artifacts/probe/linear-probe.png": [
                "plot_probe.py",
                "artifacts/probe",
                out / "linear-probe.png",
            ],
            "artifacts/stage4/latency.png": [
                "benchmark_prompt_report.py",
                "artifacts/stage4",
                "--out",
                out,
            ],
        }
        figures = sorted(
            str(path.relative_to(ROOT)) for path in (ROOT / "artifacts").rglob("*.png")
        )
        if figures != sorted(checks):
            raise ValueError(
                "The published figures differ from the figure replay inventory"
            )
        for original, (program, *args) in checks.items():
            subprocess.run(
                [sys.executable, ROOT / "scripts" / program, *args],
                cwd=ROOT,
                check=True,
            )
            expected = digest(ROOT / original)
            if digest(out / Path(original).name) != expected:
                raise ValueError(f"Reproduced PNG differs from {original}")
            print(f"{expected}  {original}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        required=True,
        type=Path,
        help="Official COCO instances_val2017.json",
    )
    verify(parser.parse_args().annotations)
