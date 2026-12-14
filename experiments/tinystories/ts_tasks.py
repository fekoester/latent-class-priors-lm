"""Task list for the TinyStories sweep: prints '<variant> <d> <seed> <S>' for every run without a result.
Runs already in progress come first, then the most expensive (largest d, then largest S), so the long runs
start early and the short ones fill in the gaps."""
import os
import sys

out = sys.argv[1]
todo = []
for d in (128, 64, 32, 16, 8):
    for S in (16, 4, 1):
        for seed in ((0,) if d == 128 else (0, 1)):  # d=128 costs ~3 s/step on one core: one seed
            for v in ("plain", "oracle", "spec"):
                run = f"{v}_d{d}_S{S}_s{seed}"
                if not os.path.exists(f"{out}/res_{run}.json"):
                    todo.append((not os.path.exists(f"{out}/state_{run}.pkl"), f"{v} {d} {seed} {S}"))
for _, t in sorted(todo, key=lambda x: x[0]):  # stable: in-progress first, then cost order
    print(t)
