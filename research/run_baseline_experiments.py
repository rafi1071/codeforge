"""Standalone reproducible runner for CODEFORGE Experiment 1 & Experiment 2."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codeforge.evaluation.experiments import save_experiment_report


if __name__ == "__main__":
    out = save_experiment_report(ROOT / "research" / "results")
    print(out.read_text(encoding="utf-8"))
