import argparse
from pathlib import Path
import sys
from statistics import mean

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
    if args.repeats < 1 or min(args.processes) < 1:
        parser.error("Число процессов и повторов должно быть положительным")
    processes = sorted(set([1] + args.processes))
    scripts = [root / "lab4Oganov/src/parallel_cg_full.py",
               root / "lab4Oganov/src/parallel_cg_simple.py",
               Path(__file__).with_name("parallel_cg.py")]
    for name in "ABC":
        rows = []
        for p in processes:
            for script in scripts:
                times, errors = [], []
                for _ in range(args.repeats):
                    row = run(script, p, [args.data / name, "--repeats", 1], args.launcher)[0]
                    times.append(row["seconds"])
                    errors.append(row["error"])
                row["seconds"] = mean(times)
                row["error"] = max(errors)
                rows.append(row)
            print(name, p, flush=True)
        save_results(rows, args.output, name)
