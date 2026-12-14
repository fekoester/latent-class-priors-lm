"""Bridge experiment, training (PyTorch; runs on CUDA or ROCm): does the word-class prior still work when words
are multi-token BPE units?

Same 2-layer pre-LN transformer, context T=128 (pieces), tied piece embeddings, AdamW, early stopping as
ts_train.py. Arms (classes = the oracle word classes of ts_prep.py):
  plain : BPE LM
  in    : INPUT-side class code. At every piece, h_t += C[class(pref_t)], pref_t = the dictionary word spelled
          by the pieces of the current word so far (causal); no code if that prefix is not a word.
  aux   : TRAINING-only auxiliary loss. A K-way head on the final hidden state predicts the class of the word
          that the NEXT piece belongs to; loss = CE_piece + LAMBDA * CE_class. Dropped at test time.
  both  : in + aux
  inrand: control for "in": the same input code, but word -> class is a fixed random permutation of the oracle
          assignment (same K, same class sizes, random membership). Separates semantic sharing from the extra
          capacity / optimisation effect of any K-row table indexed by the prefix word.
  intrain: control for "in": classes computed from this run's training split only (cls_S<S>), no test-text
          statistics (the oracle classes come from the full corpus).
  inexact: exact prefix-word table: h_t += X[pref_t], one row per dictionary word (V rows, ~V*d sparse params,
          no extra FLOPs). Strictly more expressive than any class code; the identity control.
  inexcls: inexact + the oracle class code, h_t += X[pref_t] + C[class(pref_t)]. Expressively identical to
          inexact, so any gain over inexact is statistical sharing across class mates.
  inexclst: inexcls with classes from the training split only (cls_S<S>), like intrain.
  inbh  : inexact + hashed word-bigram table, h_t += X[pref_t] + H[hash(prevword_t, pref_t)], BH_ROWS rows (default
          2^18, zero init). Most word bigrams are rare: the variance-dominated regime of n-gram tables.
  inbc  : inexact + class-bigram table Cb[class(prevword_t), class(pref_t)], (K+1)^2 rows, train-split classes
  inbhc : inexact + H + Cb. With strong decay on H (bwdX) each bigram row shrinks toward its class bigram.
Arm modifiers, appended with "-" (e.g. inexact-wd4-dr30, plain-L4):
  wdX : AdamW weight decay X on the exact table X (default: WD, as all matrices). With inexclst this shrinks each
        word's row toward 0, i.e. the word's vector toward its class vector C[class] (hierarchical shrinkage).
  drX : row dropout on the table: with probability X/100 a position gets no X[pref] (inverted scaling), training only
  rN  : low-rank table X = U[pref] W, U: (V+1) x N, W: N x d (r2 at d128 has about as many params as the class code)
  LN  : N transformer layers instead of 2
  bwdX: AdamW weight decay X on the hashed bigram table H (default: WD)
Test metrics are per WORD: the NLL of a word occurrence is the sum of its pieces' NLLs. Per-word statistics
(words_<run>.npz) and bucketed results (res_<run>.json) use the same format as ts_train.py, so ts_analyze.py and
ts_kfactor.py apply unchanged. "in" = by the previous word (the input), "out" = by the word itself (the target).

  python bpe_train.py <arm> <d> <seed> <S> <outdir>     env: BPEDATA, MAX_STEPS, PATIENCE, DEADLINE, LAMBDA
  python bpe_train.py grid <outdir> <worker> <nworkers>  env: ARMS, DS, SEEDS, SS (+ the above)
Install (AMD/ROCm): uv pip install torch --index-url https://download.pytorch.org/whl/rocm6.4 ; launcher run_bpe_local.sh
The "in" arm puts the class code on the input side only: with tied piece embeddings there is no per-word output
row to shift, so the output-side analogue of the word-level prior is the "aux" loss.
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T, B, LAYERS = 128, 64, 2
LR, WARM, WD = 2e-3, 200, 0.1
EVERY = 250
PATIENCE = int(os.environ.get("PATIENCE", 3000))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 60000))
LAMBDA = float(os.environ.get("LAMBDA", 0.25))
SAVE_EVERY_SEC = 240
EDGES = [0, 1, 2, 4, 10, 32, 100, 1000, 10 ** 12]
BUCKETS = ["0", "1", "2-3", "4-9", "10-31", "32-99", "100-999", "1000+"]


class LM(nn.Module):
    def __init__(self, NT, d, K, use_in, use_aux, V=None, cls_of=None, layers=LAYERS, rank=None, xdrop=0.0, nbh=None, nbc=None):
        super().__init__()
        self.X, self.XW, self.xdrop = None, None, xdrop                      # exact prefix-word table (V rows)
        if V is not None:
            self.X = nn.Embedding(V + 1, rank or d, padding_idx=V)
            nn.init.normal_(self.X.weight, std=0.5 / math.sqrt(d))
            if rank:                                                         # keeps the row scale ~0.5/sqrt(d)
                self.XW = nn.Linear(rank, d, bias=False)
                nn.init.normal_(self.XW.weight, std=1 / math.sqrt(rank))
            with torch.no_grad():
                self.X.weight[V].zero_()
            self.register_buffer("cls_of", torch.as_tensor(cls_of, dtype=torch.long))   # word id -> class
        self.H = max(1, d // 16)
        self.BH = nn.Embedding(nbh, d) if nbh else None                      # hashed word-bigram table
        self.BC = nn.Embedding(nbc, d) if nbc else None                      # class-bigram table
        for tb in (self.BH, self.BC):
            if tb is not None:
                nn.init.zeros_(tb.weight)
        self.E = nn.Embedding(NT, d)
        self.P = nn.Parameter(torch.randn(T, d) * 0.5 / math.sqrt(d))
        nn.init.normal_(self.E.weight, std=0.5 / math.sqrt(d))
        self.C = nn.Embedding(K + 1, d, padding_idx=K) if use_in else None    # index K = "no word yet": zero
        if use_in:
            nn.init.normal_(self.C.weight, std=0.5 / math.sqrt(d))
            with torch.no_grad():
                self.C.weight[K].zero_()
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            blk = nn.ModuleDict(dict(ln1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d, bias=False),
                                     o=nn.Linear(d, d, bias=False), ln2=nn.LayerNorm(d),
                                     f1=nn.Linear(d, 4 * d), f2=nn.Linear(4 * d, d)))
            nn.init.normal_(blk.qkv.weight, std=1 / math.sqrt(d))
            nn.init.normal_(blk.o.weight, std=1 / math.sqrt(d * 2 * layers))
            nn.init.normal_(blk.f1.weight, std=1 / math.sqrt(d))
            nn.init.normal_(blk.f2.weight, std=1 / math.sqrt(4 * d * 2 * layers))
            nn.init.zeros_(blk.f1.bias)
            nn.init.zeros_(blk.f2.bias)
            self.blocks.append(blk)
        self.lnf = nn.LayerNorm(d)
        self.aux = nn.Linear(d, K) if use_aux else None

    def forward(self, x, pc=None, bb=None):
        Bn, Tn = x.shape
        h = self.E(x) + self.P[:Tn]
        if self.X is not None:                     # pc holds prefix-word ids (V = none) for the exact arms
            xe = self.X(pc)
            if self.XW is not None:
                xe = self.XW(xe)
            if self.training and self.xdrop > 0:
                xe = xe * (torch.rand(Bn, Tn, 1, device=xe.device) >= self.xdrop).to(xe.dtype) / (1 - self.xdrop)
            h = h + xe
            if self.C is not None:
                h = h + self.C(self.cls_of[pc])
        elif self.C is not None:
            h = h + self.C(pc)
        if self.BH is not None:
            h = h + self.BH(bb[..., 0])
        if self.BC is not None:
            h = h + self.BC(bb[..., 1])
        for b in self.blocks:
            q, k, v = b.qkv(b.ln1(h)).view(Bn, Tn, 3, self.H, -1).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + b.o(a.transpose(1, 2).reshape(Bn, Tn, -1))
            h = h + b.f2(F.gelu(b.f1(b.ln2(h))))
        h = self.lnf(h)
        return h @ self.E.weight.T, (self.aux(h) if self.aux is not None else None)


def main(arm, d, seed, S, outdir):
    deadline = float(os.environ.get("DEADLINE", time.time() + 10 ** 9))
    run = f"{arm}_d{d}_S{S}_s{seed}"
    base, mods = arm.split("-")[0], arm.split("-")[1:]
    xwd, xdrop, rank, layers, bwd = WD, 0.0, None, LAYERS, WD
    for m_ in mods:
        if m_.startswith("bwd"): bwd = float(m_[3:])
        elif m_.startswith("wd"): xwd = float(m_[2:])
        elif m_.startswith("dr"): xdrop = int(m_[2:]) / 100
        elif m_.startswith("r"): rank = int(m_[1:])
        elif m_.startswith("L"): layers = int(m_[1:])
        else: sys.exit(f"unknown arm modifier {m_}")
    res_path, st_path = f"{outdir}/res_{run}.json", f"{outdir}/state_{run}.pt"
    if os.path.exists(res_path) and os.path.exists(f"{outdir}/words_{run}.npz"):
        r = json.load(open(res_path))
        if all(math.isfinite(c[2]) for c in r["curve"]) and r.get("nan_restarts", 0) < 3:
            return
        # finished by an older version that stopped at the first NaN: set it aside and train it again
        os.makedirs(f"{outdir}/invalid_nan", exist_ok=True)
        for f in (res_path, f"{outdir}/words_{run}.npz", f"{outdir}/best_{run}.pt"):
            if os.path.exists(f):
                os.replace(f, f"{outdir}/invalid_nan/{os.path.basename(f)}")
        print(run, "result had a NaN validation loss: retraining", flush=True)
    os.makedirs(outdir, exist_ok=True)
    if os.path.exists(st_path) and time.time() - os.path.getmtime(st_path) < 300:
        print(run, "busy: checkpoint written <5 min ago by another process, skipped for now", flush=True)
        return "busy"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and (torch.version.hip or "").startswith("6."):
        # torch 2.9.1 + ROCm 6.4 caused GPU page faults -> MES hang -> full GPU reset (desktop crash) on the
        # RX 7800 XT; torch 2.13 + ROCm 7.1 (~/venvs/rocm) does not. Refuse the old stack.
        sys.exit(f"refusing to run on ROCm {torch.version.hip}: use torch >= 2.13 / ROCm 7.x (~/venvs/rocm)")
    torch.manual_seed(seed)
    D = np.load(os.environ.get("BPEDATA", "tinystories/data/bpe_prep.npz"))
    NT, V, K = int(D["NT"]), int(D["V"]), int(D["K"])
    cls_w = D["cls_oracle"].astype(np.int64)
    if base in ("intrain", "inexclst", "inbh", "inbc", "inbhc"):                         # classes from the training split only
        cls_w = D[f"cls_S{S}"].astype(np.int64)
    if base == "inrand":                                         # same class sizes, random membership (fixed)
        cls_w = np.random.default_rng(12345).permutation(cls_w)
    cls = np.append(cls_w, K)                                   # cls[-1] (pref = -1) -> K = no code
    exact = base in ("inexact", "inexcls", "inexclst", "inbh", "inbc", "inbhc")
    bigram = base in ("inbh", "inbc", "inbhc")
    NBH = int(os.environ.get("BH_ROWS", 2 ** 18))
    cls_of = cls
    if exact:                                                   # stream prefix-word ids instead of classes
        cls = np.append(np.arange(V), V)                        # pref = -1 -> V = no word
    n_tr = int(D["train_woff"][S * 1_000_000])
    def stream(split, n=None):
        tok = torch.as_tensor(D[f"{split}_tok"][:n].astype(np.int32))
        pc = torch.as_tensor(cls[D[f"{split}_pref"][:n].astype(np.int64)].astype(np.int32))
        nxt = torch.as_tensor(cls[D[f"{split}_wid"][:n].astype(np.int64)].astype(np.int32))  # class of each piece's word
        return tok.to(dev), pc.to(dev), nxt.to(dev)
    def bistream(split, n=None):
        """per piece: [hashed (previous word, prefix word) row, class-bigram row]; V = none"""
        if not bigram:
            return None
        occ = D[f"{split}_occ"][:n].astype(np.int64)
        wid, woff = D[f"{split}_wid"], D[f"{split}_woff"]
        prevw = np.where(occ > 0, wid[woff[np.maximum(occ - 1, 0)]].astype(np.int64), V)
        pref = D[f"{split}_pref"][:n].astype(np.int64)
        pref = np.where(pref < 0, V, pref)
        hrow = ((prevw * (V + 1) + pref) * 2654435761) % NBH
        cw = np.append(cls_w, K)
        crow = cw[prevw] * (K + 1) + cw[pref]
        return torch.as_tensor(np.stack([hrow, crow], 1).astype(np.int32)).to(dev)
    tr_tok, tr_pc, tr_cls = stream("train", n_tr)
    va_tok, va_pc, _ = stream("val")
    tr_bb, va_bb = bistream("train", n_tr), bistream("val")
    nval = 480
    vidx = (torch.arange(nval, device=dev)[:, None] * T + torch.arange(T + 1, device=dev)[None])

    model = LM(NT, d, K, base in ("in", "both", "inrand", "intrain", "inexcls", "inexclst"), base in ("aux", "both"),
               V=V if exact else None, cls_of=cls_of if exact else None, layers=layers, rank=rank,
               xdrop=xdrop, nbh=NBH if base in ("inbh", "inbhc") else None,
               nbc=(K + 1) ** 2 if base in ("inbc", "inbhc") else None).to(dev)
    xp = [model.X.weight] if model.X is not None else []
    bp = [model.BH.weight] if model.BH is not None else []
    decay = [p for p in model.parameters() if p.dim() == 2 and not any(p is q for q in xp + bp)]  # decay on all matrices
    rest = [p for p in model.parameters() if p.dim() != 2]
    def make_opt(lr):
        o = torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": rest, "weight_decay": 0.0}]
                              + ([{"params": xp, "weight_decay": xwd}] if xp else [])
                              + ([{"params": bp, "weight_decay": bwd}] if bp else []),
                              lr=lr, betas=(0.9, 0.95), fused=(dev == "cuda"))
        return o, torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1.0, (s + 1) / WARM))
    opt, sched = make_opt(LR)
    init = copy.deepcopy(model.state_dict())
    st = dict(step=0, best_val=1e9, best_step=0, curve=[], secs=0.0, train_done=False, nan_restarts=0, lr_scale=1.0)
    best = None
    gen = torch.Generator(device=dev).manual_seed(1000 + seed)
    if os.path.exists(st_path):
        ck = torch.load(st_path, map_location=dev, weights_only=False)
        st, best = ck["st"], ck["best"]
        st.setdefault("nan_restarts", 0)
        st.setdefault("lr_scale", 1.0)
        opt, sched = make_opt(LR * st["lr_scale"])
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())
    n_params = sum(p.numel() for p in model.parameters())
    # the model is tiny: a step is launch-overhead bound, so compiling (kernel fusion) matters more than FLOPs.
    # "reduce-overhead" (HIP/CUDA graphs) is ~1.5x faster per process, but on an RX 7800 XT with several GPU
    # processes it hit a GPU page fault that hung the firmware and forced a full GPU reset: off by default.
    mode = os.environ.get("COMPILE", "default" if dev == "cuda" else "")
    fwd = torch.compile(model, mode=mode) if mode else model
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)

    def batch():
        st0 = torch.randint(0, n_tr - T - 1, (B,), device=dev, generator=gen)
        idx = st0[:, None] + torch.arange(T + 1, device=dev)[None]
        return tr_tok[idx], tr_pc[idx], tr_cls[idx].long(), (tr_bb[idx] if bigram else None)

    def val_loss():
        tot = 0.0
        model.eval()                                     # (only the table row dropout depends on this)
        with torch.no_grad(), torch.autocast(**amp):
            for i in range(0, nval, 60):
                ix = vidx[i:i + 60]
                x, pc = va_tok[ix], va_pc[ix]
                lg, _ = model(x[:, :-1], pc[:, :-1], va_bb[ix][:, :-1] if bigram else None)     # eager: the compiled graph gave NaN here (aux, d=64)
                tot += F.cross_entropy(lg.float().reshape(-1, NT), x[:, 1:].reshape(-1).long()).item() * len(ix)
        model.train()
        return tot / nval

    def save():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), st=st, best=best,
                        gen=gen.get_state()), st_path + ".tmp")
        os.replace(st_path + ".tmp", st_path)

    t_start = t_save = time.time()
    while not st["train_done"]:
        x, pc, nc, bb = batch()
        with torch.autocast(**amp):
            lg, ax = fwd(x[:, :-1], pc[:, :-1], bb[:, :-1] if bb is not None else None)
            loss = F.cross_entropy(lg.float().reshape(-1, NT), x[:, 1:].reshape(-1).long())
            tot = loss + (LAMBDA * F.cross_entropy(ax.float().reshape(-1, K), nc[:, 1:].reshape(-1)) if ax is not None else 0)
        opt.zero_grad(set_to_none=True)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        st["step"] += 1
        if st["step"] % EVERY == 0:
            vl = val_loss()
            if not math.isfinite(vl) and st["nan_restarts"] < 3:
                # diverged: roll back to the best weights (or the init), fresh AdamW at half the lr, re-warm-up
                st["nan_restarts"] += 1
                st["lr_scale"] *= 0.5
                model.load_state_dict(best if best is not None else init)
                opt, sched = make_opt(LR * st["lr_scale"])
                st["best_step"] = st["step"]                 # patience restarts from here
                print(run, f"non-finite val loss at step {st['step']}: rollback #{st['nan_restarts']}, "
                           f"lr x{st['lr_scale']}", flush=True)
                continue
            st["curve"].append([st["step"], round(loss.item(), 4), round(vl, 4)])
            if vl < st["best_val"]:
                st.update(best_val=vl, best_step=st["step"])
                best = copy.deepcopy(model.state_dict())
            print(run, st["curve"][-1], flush=True)
            if st["step"] - st["best_step"] >= PATIENCE or st["step"] >= MAX_STEPS or not math.isfinite(vl):
                st["train_done"] = True
            now = time.time()
            if st["train_done"] or now - t_save > SAVE_EVERY_SEC or now > deadline - 30:
                st["secs"] += now - t_start
                t_start = t_save = now
                save()
                if now > deadline - 30 and not st["train_done"]:
                    return
    if time.time() > deadline - 240:
        return

    if best is None:
        print(run, "FAILED: diverged before any finite validation loss", flush=True)
        if os.path.exists(st_path):
            os.replace(st_path, st_path + ".failed")
        return "failed"
    # ---- test: per-piece NLL -> per-word-occurrence NLL -> per-word-type statistics
    t0 = time.time()
    model.load_state_dict(best)
    model.eval()
    te_tok, te_pc, _ = stream("test")
    te_bb = bistream("test")
    n = (len(te_tok) - 1) // T
    nll = torch.empty(n * T, device=dev)
    with torch.no_grad(), torch.autocast(**amp):
        for i in range(0, n, 256):
            ix = torch.arange(i, min(n, i + 256), device=dev)[:, None] * T + torch.arange(T + 1, device=dev)[None]
            x = te_tok[ix]
            lg, _ = model(x[:, :-1], te_pc[ix][:, :-1], te_bb[ix][:, :-1] if bigram else None)
            nll[i * T:(i + len(ix)) * T] = F.cross_entropy(lg.float().reshape(-1, NT), x[:, 1:].reshape(-1).long(),
                                                           reduction="none")
    nll = nll.double().cpu().numpy()
    m = len(nll)
    occ = D["test_occ"][1:m + 1].astype(np.int64)           # piece t+1 is predicted at position t
    wid_all = D["test_wid"].astype(np.int64)
    woff = D["test_woff"]
    first, last = occ[0] + 1, occ[-1] - 1                    # only words whose pieces are all inside [1, m]
    wn = np.bincount(occ, weights=nll)[first:last + 1]
    ww = wid_all[woff[first:last + 1]]                       # word type of each occurrence
    wprev = wid_all[woff[first - 1:last]]                    # the preceding word (the "input")
    cnt = D[f"cnt_S{S}"]
    out = dict(run=run, variant=arm, d=d, seed=seed, S=S, params=n_params, NT=NT, V=V, K=K, LAMBDA=LAMBDA,
               xwd=xwd, xdrop=xdrop, rank=rank, layers=layers, bwd=bwd, nbh=NBH if bigram else None,
               best_val=st["best_val"], best_step=st["best_step"], steps=st["step"], curve=st["curve"],
               nan_restarts=st["nan_restarts"], lr_scale=st["lr_scale"],
               secs=round(st["secs"], 1), test_secs=round(time.time() - t0, 1),
               test_nll=float(wn.mean()), test_nll_piece=float(nll.mean()),
               pieces_per_word=float(m / len(np.unique(occ))), test_cmass=0.0, buckets=BUCKETS)
    for name, tok in (("by_input", wprev), ("by_target", ww)):
        bk = np.searchsorted(EDGES, cnt[tok], side="right") - 1
        out[name] = [[int((bk == j).sum()), float(wn[bk == j].sum()), float((wn[bk == j] ** 2).sum()), 0.0]
                     for j in range(len(BUCKETS))]
    words = {}
    for name, tok in (("in", wprev), ("out", ww)):
        words[f"{name}_n"] = np.bincount(tok, minlength=V).astype(np.int32)
        words[f"{name}_nll"] = np.bincount(tok, weights=wn, minlength=V)
        words[f"{name}_nll2"] = np.bincount(tok, weights=wn ** 2, minlength=V)
        words[f"{name}_cm"] = np.zeros(V)
    np.savez_compressed(f"{outdir}/words_{run}.tmp.npz", **words)
    os.replace(f"{outdir}/words_{run}.tmp.npz", f"{outdir}/words_{run}.npz")
    torch.save(best, f"{outdir}/best_{run}.pt")
    with open(res_path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(res_path + ".tmp", res_path)
    if os.path.exists(st_path):
        os.remove(st_path)
    print(run, "DONE", out["test_nll"], "nats/word", out["test_nll_piece"], "nats/piece", flush=True)


def grid(outdir, worker, nworkers):
    """Local driver: worker i of n runs tasks i::n of the grid, seed-major so a partial sweep is a complete grid.
    Every run is resumable; rerunning the same command continues where it stopped."""
    arms = os.environ.get("ARMS", "plain,in,aux,both").split(",")
    ds = [int(x) for x in os.environ.get("DS", "64,128").split(",")]
    seeds = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
    Ss = [int(x) for x in os.environ.get("SS", "16,4,1").split(",")]
    tasks = [(a, d, s, S) for s in seeds for S in Ss for d in sorted(ds, reverse=True) for a in arms]
    os.makedirs(outdir, exist_ok=True)
    todo = tasks[worker::nworkers]
    while todo:                                    # runs another process is training are retried later
        busy = []
        for t in todo:
            if time.time() > float(os.environ.get("DEADLINE", 1e18)) - 120:
                return
            t0 = time.time()
            if main(*t, outdir) == "busy":
                busy.append(t)
            else:
                print(f"[worker {worker}] {t} {time.time() - t0:.0f}s", flush=True)
        if busy:
            time.sleep(120)
        todo = busy


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "grid":
        grid(a[1], int(a[2]), int(a[3]))
    else:
        main(a[0], int(a[1]), int(a[2]), int(a[3]), a[4])
