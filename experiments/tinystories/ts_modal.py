"""Run the TinyStories sweep on Modal GPUs (one run per container, fanned out with .map).

  modal run tinystories/ts_modal.py --bench            # one short d=128 run: step time on the GPU
  modal run --detach tinystories/ts_modal.py           # the full sweep; results land in a Modal Volume
  modal volume get toyworld-ts-results / tinystories/results_gpu   # fetch res_*.json afterwards
  modal run --detach tinystories/ts_modal.py --subdir conv --max-steps 60000 --patience 3000 --seeds 3
                                                       # train to convergence (early stopping), into /conv
Each run is ts_train.py unchanged (no DEADLINE, so it trains straight through). With --subdir the run works
directly in the volume, so its state pickle survives a preemption and the retry resumes from it.
"""
import json
import os

import modal

GPU = "L4"
app = modal.App("toyworld-tinystories")
vol = modal.Volume.from_name("toyworld-ts-results", create_if_missing=True)
here = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("jax[cuda12]==0.6.2", "optax", "numpy")
         .add_local_file(f"{here}/data/ts_prep.npz", "/data/ts_prep.npz")
         .add_local_file(f"{here}/ts_train.py", "/root/ts_train.py"))


@app.function(image=image, gpu=GPU, timeout=3 * 3600, volumes={"/vol": vol}, max_containers=12,
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run(task):
    import sys
    import threading
    import time
    v, d, seed, S, max_steps, patience, subdir = (tuple(task) + ("",))[:7]
    os.environ.update(TSDATA="/data/ts_prep.npz", MAX_STEPS=str(max_steps), PATIENCE=str(patience))
    sys.path.insert(0, "/root")
    import ts_train  # reads MAX_STEPS / PATIENCE at import
    out = f"/vol/{subdir}" if subdir else "/tmp/out"
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()
    if subdir:  # commit the state pickle ts_train saves every 240 s, so a retry can resume
        def committer():
            while not stop.wait(300):
                try:
                    vol.commit()
                except Exception as e:  # noqa: BLE001
                    print("commit failed:", e, flush=True)
        threading.Thread(target=committer, daemon=True).start()
    t0 = time.time()
    ts_train.main(v, d, seed, S, out)
    stop.set()
    name = f"res_{v}_d{d}_S{S}_s{seed}.json"
    res = json.load(open(f"{out}/{name}"))
    res["gpu"], res["wall"] = GPU, round(time.time() - t0, 1)
    if subdir:
        vol.commit()
    elif max_steps >= 1000:  # benchmark runs are not stored
        with open(f"/vol/{name}", "w") as f:
            json.dump(res, f)
        vol.commit()
    return name, res["wall"], res["steps"], res["best_step"], res["test_nll"]


@app.local_entrypoint()
def main(bench: bool = False, max_steps: int = 6000, patience: int = 1500, seeds: int = 2, subdir: str = ""):
    if bench:
        print(run.remote(("plain", 128, 0, 16, 500, 10 ** 6)))
        return
    try:
        names = {os.path.basename(e.path) for e in vol.listdir(subdir or "/")}
    except Exception:  # noqa: BLE001  (subdir does not exist yet)
        names = set()
    # a run counts as done once its per-word file exists (older results without it are redone)
    done = names if not subdir else {n.replace("words_", "res_").replace(".npz", ".json")
                                     for n in names if n.startswith("words_")}
    tasks = [(v, d, s, S, max_steps, patience, subdir)
             for d in (128, 64, 32, 16, 8) for S in (16, 4, 1) for s in range(seeds)
             for v in ("plain", "oracle", "spec") if f"res_{v}_d{d}_S{S}_s{s}.json" not in done]
    print(len(tasks), "runs to do", flush=True)
    for out in run.map(tasks, order_outputs=False, return_exceptions=True):
        print(out, flush=True)
    print("SWEEP_DONE", flush=True)
