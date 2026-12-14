"""Task list for the held-out scaling study, and the 'what is left to run' query used by the drivers.

  python scale_tasks.py <grid: workstation|container> <outdir>   -> prints unfinished tasks, in-progress first
"""
import json
import os
import sys


def grid(name):
    """(priority, variant, d, seed, T, needs): a task with `needs` = T' extends the finished T' run."""
    t = []
    if name == "workstation":  # d = 256 runs at ~0.7 s/step with 14 jobs; sized to finish overnight
        for s in range(4):
            for v in ("base", "spec", "oracle", "base_wd"):
                if not (v == "base_wd" and s == 3):
                    t.append((1, v, 256, s, 16000, None))
        for d in (128, 64, 32, 16, 8):
            for s in range(6):
                for v in ("base", "spec", "oracle", "base_wd"):
                    t.append((2, v, d, s, 16000, None))
        for d in (256, 64, 128):  # learning-rate sweep: is a width plateau an artefact of a fixed lr?
            for lr in ("0.001", "0.0003"):
                for s in range(2):
                    for v in ("base", "oracle"):
                        t.append((2.5, f"{v}-lr{lr}", d, s, 8000, None))
        for d in (32, 64, 128):
            for s in range(3):
                for v in ("base", "spec", "base_wd"):
                    t.append((3, v, d, s, 64000, 16000))
        for d in (16, 64):
            for s in range(4):
                t.append((4, "bethe", d, s, 16000, None))
    elif name == "container":  # d = 512: ~1 s/step with 4 runs on 4 cores
        for v, s in (("base", 0), ("oracle", 0), ("spec", 0), ("base", 1)):
            t.append((1, v, 512, s, 16000, None))
        # data scaling at d = 128: F x facts per name (F = 1 is in the main grid); generalisation peaks early,
        # so short budgets suffice; cheapest first so that every F gets a point
        for F, s in ((4, 0), (2, 0), (2, 1), (4, 1)):
            for v in ("base", "oracle"):
                t.append((2, f"{v}-F{F}", 128, s, 4000, None))
        for s in range(2):
            for v in ("base", "oracle"):
                t.append((3, f"{v}-F8", 128, s, 8000, None))
        for F in (8, 4, 2):
            for s in range(2):
                for v in ("base", "oracle"):
                    t.append((4, f"{v}-F{F}", 32, s, 8000, None))
    return t


if __name__ == "__main__":
    name, out = sys.argv[1], sys.argv[2]
    todo = []
    for pr, v, d, s, T, needs in grid(name):
        run = f"{v}_d{d}_s{s}"
        if os.path.exists(f"{out}/res_{run}_T{T}.json"):
            continue
        if needs and not os.path.exists(f"{out}/res_{run}_T{needs}.json"):
            continue
        prog = f"{out}/prog_{run}.json"
        started = os.path.exists(prog) and (not needs or json.load(open(prog))["it"] > needs)
        todo.append((0 if started else 1, pr, v, d, s, T))
    # workstation: resume in-progress runs first; container: strict priority order
    order = (lambda x: (x[0], x[1])) if name == "workstation" else (lambda x: x[1])
    for _, pr, v, d, s, T in sorted(todo, key=order):
        print(v, d, s, T)
