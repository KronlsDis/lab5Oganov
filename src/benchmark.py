import argparse
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "lab4Oganov/src"))
from benchmark import run, save_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--processes", type=int, nargs="+", default=[1, 4, 9, 16])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--launcher", default="mpiexec")
    args = parser.parse_args()
    for name in "ABC":
        rows = []
        for p in args.processes:
            options = [args.data / name, "--repeats", args.repeats]
            rows.extend(run(root / "lab4Oganov/src/experiment.py", p, [*options, "--cg-only"], args.launcher))
            rows.extend(run(Path(__file__).with_name("parallel_cg.py"), p, options, args.launcher))
            print(name, p, flush=True)
        save_results(rows, args.output, name)
