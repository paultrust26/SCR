"""Runs one continual fine-tuning sequence from the paper and writes the scores after every stage to a JSON file.

    python examples/run_sequence.py --model Qwen/Qwen3-1.7B --order reverse --trainer lwf --repair scr --seed 0

Use --repair none for the matching run without repair. A full run evaluates the general benchmarks after every stage;
--no-general skips them for a faster check.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scr.config import ProbeConfig  # noqa: E402
from scr.sequence import ORDERS, REPAIRS, TRAINERS, run_sequence  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--order", choices=list(ORDERS), default="forward")
    ap.add_argument("--trainer", choices=TRAINERS, default="lwf")
    ap.add_argument("--repair", choices=REPAIRS, default="scr")
    ap.add_argument("--seed", type=int, default=0, help="seed index: 0, 1 or 2 in the paper")
    ap.add_argument("--steps", type=int, default=None, help="steps per task (default 200 for Qwen3, 600 otherwise)")
    ap.add_argument("--no-general", action="store_true", help="skip IFEval, MMLU and GSM8K")
    ap.add_argument("--probes", type=int, default=None, help="probe pairs per task (default 200, as in the paper)")
    ap.add_argument("--max-test", type=int, default=None, help="score only this many examples per test (quick check)")
    ap.add_argument("--out", default=None, help="JSON output path")
    a = ap.parse_args()
    out = a.out or f"results_{a.model.split('/')[-1]}_{a.order}_{a.trainer}_{a.repair}_seed{a.seed}.json"
    probes = ProbeConfig.default(max_pairs=a.probes) if a.probes else None
    res = run_sequence(a.model, a.order, a.trainer, a.repair, a.seed, a.steps, general=not a.no_general,
                       out_path=out, probe_config=probes, max_test=a.max_test)
    final = [t for t in res["summary"] if not t.endswith("_pre_repair")][-1]
    print("final", {k: round(100 * v, 1) for k, v in res["summary"][final].items()}, "->", out)


if __name__ == "__main__":
    main()
