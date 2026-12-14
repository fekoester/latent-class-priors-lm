"""GPT-2-style LM on FineWeb (modded-nanogpt GPT-2 token shards): class priors for sparse embedding tables.

Arms (tables added to the token embedding at the input; all extra tables zero-init):
  plain : pre-LN GPT, width d, L layers, d/64 heads, learned positions, tied embeddings (vocab padded to 50304)
  tc    : + C[class(x_t)]                          token-class code, K+1 rows (classes from fw_prep.py, train data)
  bh    : + H[hash(x_{t-1}, x_t)]                  hashed token-bigram table, BH_ROWS rows (default 5 * 50304, the
                                                   size of the modded-nanogpt bigram embedding; there it feeds every
                                                   layer, here only the input)
  bc    : + Cb[class(x_{t-1}), class(x_t)]         class-bigram table, (K+1)^2 rows
  bhc   : + H + Cb                                 class-bigram prior under the hashed bigram table
  bhr   : + H + Cb with RANDOM classes (fixed permutation of the class labels: same K, same class sizes, same
          parameter count as bhc). Separates class semantics from the capacity of the extra table.
  bcr   : Cb with random classes only
Modifiers ("-" separated): rowsN = N rows in H (e.g. bh-rows317569 has as many parameters as bhc), bwdX = AdamW weight decay X on H (default WD; with Cb present decay pulls H + Cb toward
Cb, i.e. shrinks each bigram row toward its class bigram), ewdX = weight decay X on the token embedding E.
Training: one pass over the first D training tokens, cut into T-token chunks in a seed-dependent order; AdamW
(0.9, 0.95), weight decay WD on matrices, lr LR with 2% warmup and linear decay to 0.1 LR; bf16 autocast (fp16 +
loss scaling where bf16 is unsupported); micro-batches of MB sequences, ACC accumulation steps.
Eval: per-token NLL on val tokens [VAL0, VAL0 + NVAL) of fineweb_val_000000.bin, with sums by training count of the
target token and of the input bigram (x_{t-1}, x_t), written to res_<run>.json.
usage: python fw_train.py <arm> <d> <L> <seed> <D> <outdir>       env: FWDATA, FWPREP, T, MB, ACC, LR, MAX_STEPS
       python fw_train.py grid <outdir>                            env: ARMS, DS, LS, SEEDS, DTOKS (comma lists)
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V, VP = 50257, 50304
T = int(os.environ.get("T", 1024))
MB = int(os.environ.get("MB", 8))
ACC = int(os.environ.get("ACC", 4))
LR = float(os.environ.get("LR", 1.5e-3))
WD = 0.1
EVERY = int(os.environ.get("EVERY", 250))
VAL0, NVAL, NVAL_FAST = 2 ** 20, 10 * 2 ** 20, 2 ** 20
DATA = os.environ.get("FWDATA", "data")
PREP = os.environ.get("FWPREP", "data/fw_prep_K256.npz")
BH_ROWS = int(os.environ.get("BH_ROWS", 5 * VP))
SAVE_EVERY_SEC = 900
CNT_EDGES = [0, 1, 10, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 12]
CNT_NAMES = ["0", "1-9", "10-99", "100-999", "1k-10k", "10k-100k", "100k+"]


def shard(path, n=None, start=0):
    hdr = np.fromfile(path, dtype=np.int32, count=256)
    assert hdr[0] == 20240520, f"bad shard header in {path}"
    n = int(hdr[2]) - start if n is None else n
    return np.memmap(path, dtype=np.uint16, mode="r", offset=256 * 4 + 2 * start, shape=(n,))


def train_tokens(D):
    out, have, i = [], 0, 1
    while have < D + 1:
        p = f"{DATA}/fineweb_train_{i:06d}.bin"
        if not os.path.exists(p):
            if have >= D + 1 - T:                                 # a shard holds exactly 10^8: lose < 1 chunk
                break
            sys.exit(f"need {D + 1} training tokens but {p} is missing")
        t = np.asarray(shard(p))[: D + 1 - have]
        out.append(t); have += len(t); i += 1
    return np.concatenate(out)


class GPT(nn.Module):
    def __init__(self, d, L, K, cls, use_tc, nbh, use_bc):
        super().__init__()
        self.H, self.K = d // 64, K
        self.E = nn.Embedding(VP, d)
        self.P = nn.Parameter(torch.randn(T, d) * 0.02)
        nn.init.normal_(self.E.weight, std=0.02)
        self.register_buffer("cls", torch.as_tensor(np.append(cls, K), dtype=torch.long))   # index VP -> none
        self.C = nn.Embedding(K + 1, d) if use_tc else None
        self.BH = nn.Embedding(nbh, d) if nbh else None
        self.BC = nn.Embedding((K + 1) ** 2, d) if use_bc else None
        for tb in (self.C, self.BH, self.BC):
            if tb is not None:
                nn.init.zeros_(tb.weight)
        self.blocks = nn.ModuleList()
        for _ in range(L):
            blk = nn.ModuleDict(dict(ln1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d, bias=False),
                                     o=nn.Linear(d, d, bias=False), ln2=nn.LayerNorm(d),
                                     f1=nn.Linear(d, 4 * d, bias=False), f2=nn.Linear(4 * d, d, bias=False)))
            for n_, p_ in blk.items():
                if isinstance(p_, nn.Linear):
                    nn.init.normal_(p_.weight, std=0.02 / (math.sqrt(2 * L) if n_ in ("o", "f2") else 1))
            self.blocks.append(blk)
        self.lnf = nn.LayerNorm(d)

    def forward(self, x, prev):
        """x: (b, t) tokens; prev: (b, t) previous tokens (VP = none). Returns final hidden states."""
        Bn, Tn = x.shape
        h = self.E(x) + self.P[:Tn]
        if self.C is not None or self.BC is not None:
            cx, cp = self.cls[x], self.cls[prev]
            if self.C is not None:
                h = h + self.C(cx)
            if self.BC is not None:
                h = h + self.BC(cp * (self.K + 1) + cx)
        if self.BH is not None:
            h = h + self.BH(((prev * VP + x) * 2654435761) % self.BH.num_embeddings)
        for b in self.blocks:
            q, k, v = b.qkv(b.ln1(h)).view(Bn, Tn, 3, self.H, -1).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + b.o(a.transpose(1, 2).reshape(Bn, Tn, -1))
            h = h + b.f2(F.gelu(b.f1(b.ln2(h))))
        return self.lnf(h)


def nll_of(model, h, y):
    lg = (h @ model.E.weight.T).float()
    return F.cross_entropy(lg.reshape(-1, VP), y.reshape(-1), reduction="none").view(y.shape)


def main(arm, d, L, seed, D, outdir):
    run = f"{arm}_d{d}_L{L}_D{D // 10 ** 6}M_s{seed}"
    res_path, st_path = f"{outdir}/res_{run}.json", f"{outdir}/state_{run}.pt"
    if os.path.exists(res_path):
        return
    os.makedirs(outdir, exist_ok=True)
    base, mods = arm.split("-")[0], arm.split("-")[1:]
    bwd, ewd, nbh = WD, WD, BH_ROWS
    for m_ in mods:
        if m_.startswith("rows"): nbh = int(m_[4:])
        elif m_.startswith("bwd"): bwd = float(m_[3:])
        elif m_.startswith("ewd"): ewd = float(m_[3:])
        else: sys.exit(f"unknown modifier {m_}")
    assert base in ("plain", "tc", "bh", "bc", "bhc", "bhr", "bcr"), base
    dev = "cuda"
    bf16 = torch.cuda.is_bf16_supported()
    amp = dict(device_type="cuda", dtype=torch.bfloat16 if bf16 else torch.float16)
    torch.manual_seed(seed)
    P = np.load(PREP)
    K, cls, cnt, bk, bc = int(P["K"]), P["cls"], P["cnt"], P["bk"], P["bc"]
    if base in ("bhr", "bcr"):                                   # random classes, same sizes; "none" stays none
        cls = cls.copy()
        has = cls < K
        cls[has] = np.random.default_rng(12345).permutation(cls[has])
    model = GPT(d, L, K, cls, base == "tc", nbh if base in ("bh", "bhc", "bhr") else None,
                base in ("bc", "bhc", "bhr", "bcr")).to(dev)
    special = {id(model.E.weight): ewd}
    if model.BH is not None:
        special[id(model.BH.weight)] = bwd
    groups = [{"params": [p for p in model.parameters() if p.dim() == 2 and id(p) not in special], "weight_decay": WD},
              {"params": [p for p in model.parameters() if p.dim() != 2], "weight_decay": 0.0}]
    groups += [{"params": [p], "weight_decay": special[id(p)]} for p in model.parameters() if id(p) in special]
    opt = torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler(enabled=not bf16)
    steps = D // (MB * ACC * T)
    steps = min(steps, int(os.environ.get("MAX_STEPS", 10 ** 9)))
    warm = max(1, steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 1.0 - 0.9 * max(0, s - warm) / max(1, steps - warm)))
    tok = torch.as_tensor(train_tokens(D).astype(np.int32))
    steps = min(steps, (len(tok) - 1) // T // (MB * ACC))        # pinned host copy; chunks gathered per step
    nchunk = (len(tok) - 1) // T
    order = torch.as_tensor(np.random.default_rng(seed).permutation(nchunk))
    vtok = torch.as_tensor(np.asarray(shard(f"{DATA}/fineweb_val_000000.bin", NVAL + 2, VAL0 - 1)).astype(np.int64))
    st = dict(step=0, curve=[], secs=0.0)
    if os.path.exists(st_path):
        ck = torch.load(st_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); st = ck["st"]
    n_params = sum(p.numel() for p in model.parameters())
    fwd = torch.compile(model)
    ar = torch.arange(-1, T + 1)

    def get(chunks):
        idx = chunks[:, None] * T + ar[None]                     # prev token at -1, targets up to T
        w = tok[idx.clamp(min=0)].long()
        w[idx < 0] = VP
        w = w.to(dev, non_blocking=True)
        return w[:, 1:-1], w[:, :-2], w[:, 2:]                    # x, prev, y

    def evaluate(n):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast(**amp):
            for i in range(0, n, MB * T):                       # vtok[j] is the previous token of x = vtok[j + 1]
                m = min(MB * T, n - i) // T * T
                if m == 0:
                    break
                seg = vtok[i: i + m + 2].to(dev)
                x, prev, y = seg[1: m + 1].view(-1, T), seg[0: m].view(-1, T), seg[2: m + 2].view(-1, T)
                out.append(nll_of(model, fwd(x, prev), y).flatten())
        model.train()
        return torch.cat(out)

    t_start = t_save = time.time()
    s0 = st["step"]
    print(f"{run}: {n_params / 1e6:.1f}M params, {steps} steps of {MB * ACC * T} tokens, bf16={bf16}", flush=True)
    while st["step"] < steps:
        s = st["step"]
        for a_ in range(ACC):
            x, prev, y = get(order[(s * ACC + a_) * MB: (s * ACC + a_ + 1) * MB])
            with torch.autocast(**amp):
                loss = nll_of(model, fwd(x, prev), y).mean() / ACC
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        st["step"] += 1
        if st["step"] % EVERY == 0 or st["step"] == steps:
            vl = evaluate(NVAL_FAST).mean().item()
            st["curve"].append([st["step"], round(loss.item() * ACC, 4), round(vl, 4)])
            now = time.time()
            print(run, st["curve"][-1], f"{(st['step'] - s0) * MB * ACC * T / (now - t_start):.0f} tok/s (this session)",
                  f"{(now - t_start) / 3600:.2f}h", flush=True)
            if now - t_save > SAVE_EVERY_SEC and st["step"] < steps:
                st["secs"] += now - t_save; t_save = now
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                scaler=scaler.state_dict(), st=st), st_path + ".tmp")
                os.replace(st_path + ".tmp", st_path)
    st["secs"] += time.time() - t_save
    t0 = time.time()
    nll = evaluate(NVAL).double().cpu().numpy()
    vt = vtok.numpy()
    x, prev, y = vt[1:len(nll) + 1], vt[:len(nll)], vt[2:len(nll) + 2]
    ky = np.searchsorted(CNT_EDGES, cnt[y], side="right") - 1
    key = prev * VP + x
    pos = np.clip(np.searchsorted(bk, key), 0, len(bk) - 1)
    kc = np.where(bk[pos] == key, bc[pos], 0)
    kb = np.searchsorted(CNT_EDGES, kc, side="right") - 1
    out = dict(run=run, arm=arm, d=d, L=L, seed=seed, D=D, params=n_params, steps=steps, tokens_per_step=MB * ACC * T,
               lr=LR, bwd=bwd, ewd=ewd, bh_rows=nbh if model.BH is not None else None, K=K, bf16=bf16,
               val_loss=float(nll.mean()), n_val=len(nll), curve=st["curve"], secs=round(st["secs"], 1),
               eval_secs=round(time.time() - t0, 1), buckets=CNT_NAMES,
               by_target=[[int((ky == j).sum()), float(nll[ky == j].sum())] for j in range(len(CNT_NAMES))],
               by_bigram=[[int((kb == j).sum()), float(nll[kb == j].sum())] for j in range(len(CNT_NAMES))])
    with open(res_path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(res_path + ".tmp", res_path)
    np.save(f"{outdir}/nll_{run}.npy", nll.astype(np.float16))
    if os.path.exists(st_path):
        os.remove(st_path)
    print(run, "DONE val", out["val_loss"], flush=True)


def grid(outdir):
    L_ = lambda k, dflt: os.environ.get(k, dflt).split(",")
    for D in [int(float(x)) for x in L_("DTOKS", "1e8")]:
        for s in [int(x) for x in L_("SEEDS", "0")]:
            for d in [int(x) for x in L_("DS", "384")]:
                for L in [int(x) for x in L_("LS", "6")]:
                    for a in L_("ARMS", "plain,tc,bh,bc,bhc"):
                        t0 = time.time()
                        main(a, d, L, s, D, outdir)
                        print(f"[grid] {a} d{d} L{L} D{D} s{s} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "grid":
        grid(a[1])
    else:
        main(a[0], int(a[1]), int(a[2]), int(a[3]), int(float(a[4])), a[5])
