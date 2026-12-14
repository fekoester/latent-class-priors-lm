"""Stage 0, part 1: per-token NLL of OpenAI GPT-2 small on the modded-nanogpt FineWeb val shard.

Plain PyTorch (no transformers): loads the HF pytorch_model.bin. Windows of 1024 tokens with stride 512; the first
window is scored in full, later windows only on their second half (>= 512 tokens of context).
Writes nll.npy (float32, nll[i] = -log p(tok[i] | tok[<i]), NaN where unscored) and tok.npy for the scored range.
usage: python stage0_lm.py <data_dir> <n_tokens> [batch]
"""
import math, sys, time
import numpy as np
import torch
import torch.nn.functional as F

data, NTOK = sys.argv[1], int(sys.argv[2])
B = int(sys.argv[3]) if len(sys.argv) > 3 else 8
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda" and (torch.version.hip or "").startswith("6."):
    sys.exit("refusing to run on ROCm 6.x (GPU page faults on this machine); use ~/venvs/rocm")

hdr = np.fromfile(f"{data}/fineweb_val_000000.bin", dtype=np.int32, count=256)
assert hdr[0] == 20240520 and hdr[1] == 1
toks = np.fromfile(f"{data}/fineweb_val_000000.bin", dtype=np.uint16, count=NTOK, offset=256 * 4).astype(np.int64)

sd = torch.load(f"{data}/pytorch_model.bin", map_location="cpu", weights_only=True)
sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
L, D, H, T = 12, 768, 12, 1024


def W(k):
    return sd[k].to(dev, torch.float32)


wte, wpe = W("wte.weight"), W("wpe.weight")
blocks = [{n: W(f"h.{i}.{n}") for n in ("ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias",
                                         "attn.c_proj.weight", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias",
                                         "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias")}
          for i in range(L)]
lnf_w, lnf_b = W("ln_f.weight"), W("ln_f.bias")


@torch.no_grad()
def forward(x):                                   # x: (b, t) -> log-probs (b, t, V)
    b, t = x.shape
    h = wte[x] + wpe[:t]
    for p in blocks:                              # HF Conv1D: y = x @ W + b, W is (in, out)
        a = F.layer_norm(h, (D,), p["ln_1.weight"], p["ln_1.bias"], 1e-5)
        q, k, v = (a @ p["attn.c_attn.weight"] + p["attn.c_attn.bias"]).split(D, dim=-1)
        q, k, v = (z.view(b, t, H, D // H).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, D)
        h = h + y @ p["attn.c_proj.weight"] + p["attn.c_proj.bias"]
        a = F.layer_norm(h, (D,), p["ln_2.weight"], p["ln_2.bias"], 1e-5)
        a = F.gelu(a @ p["mlp.c_fc.weight"] + p["mlp.c_fc.bias"], approximate="tanh")
        h = h + a @ p["mlp.c_proj.weight"] + p["mlp.c_proj.bias"]
    h = F.layer_norm(h, (D,), lnf_w, lnf_b, 1e-5)
    return F.log_softmax(h @ wte.T, dim=-1)       # tied head


nll = np.full(NTOK, np.nan, dtype=np.float32)
starts = list(range(0, NTOK - T, T // 2))
t0 = time.time()
for bi in range(0, len(starts), B):
    ss = starts[bi:bi + B]
    x = torch.from_numpy(np.stack([toks[s:s + T + 1] for s in ss])).to(dev)
    lp = forward(x[:, :-1])
    tgt_lp = lp.gather(-1, x[:, 1:, None])[..., 0].float().cpu().numpy()     # predicts tokens s+1 .. s+T
    for j, s in enumerate(ss):
        lo = 0 if s == 0 else T // 2
        nll[s + 1 + lo: s + 1 + T] = -tgt_lp[j, lo:]
    if bi % (50 * B) == 0:
        done = np.isfinite(nll).sum()
        print(f"{done} scored, mean nll {np.nanmean(nll):.4f}, {done / (time.time() - t0):.0f} tok/s", flush=True)
np.save("nll.npy", nll)
np.save("tok.npy", toks.astype(np.int32))
print(f"done: {np.isfinite(nll).sum()} tokens scored, mean nll {np.nanmean(nll):.4f} nats/token, {time.time() - t0:.0f}s")
