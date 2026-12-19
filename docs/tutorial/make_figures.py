"""Builds every figure in docs/tutorial/README.md from the published TinyChaucer checkpoint and its training logs.

    python docs/tutorial/make_figures.py          # needs torch, transformers, matplotlib, pillow

Everything that describes TinyChaucer is measured here: token splits, embedding neighbours, attention maps,
next-token probabilities, an MLP neuron, the parameter budget, the logged loss / learning rate / gradient norm.
Two figures are labelled toy examples (the gradient-descent animation and the RoPE rotation picture); they
illustrate an idea, not this model. Numbers the text cites are written to figures/facts.json.
"""
import io
import json
import math
import random
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from transformers import AutoTokenizer, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "dist" / "tinychaucer-15m"
LOG5 = json.loads((ROOT / "results" / "train_log.json").read_text())
LOG10 = json.loads((ROOT / "results" / "e10" / "train_log.json").read_text())
CORPUS = ROOT / "path_b" / "data" / "middle_english_corpus.txt"  # the same Gutenberg books, cleaned the same way
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# Palette (validated reference palette: first three categorical slots, blue sequential ramp)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", RAMP)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})
FACTS = {}


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def title(ax, text, sub=None):
    ax.set_title(text, loc="left", fontsize=11, color=INK, pad=18 if sub else 8)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


torch.manual_seed(0)
random.seed(0)
tok = AutoTokenizer.from_pretrained(CKPT)
model = LlamaForCausalLM.from_pretrained(CKPT, attn_implementation="eager").eval()
V = len(tok)


# ---------------------------------------------------------------- 1. tokenizer
def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTE_DEC = _byte_decoder()


def pieces(text):
    out = []
    for t in tok.convert_ids_to_tokens(tok.encode(text)):
        raw = bytes(BYTE_DEC[c] for c in t)
        try:
            out.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            out.append(f"<{raw.hex().upper()}>")  # half of a multi-byte character
    return out


TOK_SAMPLES = [
    ("Middle English (Chaucer)", "Whan that Aprille with his shoures soote"),
    ("Modern English", "When April with its sweet showers"),
    ("Recipe (Forme of Cury)", "Take pork and seeþ it wel"),
    ("Rare letter ȝ (yogh)", "Þe kny3t ȝede to þe castel"),
]
fig, ax = plt.subplots(figsize=(9.5, 3.6))
ax.set_xlim(0, 100); ax.set_ylim(0, len(TOK_SAMPLES) * 2.2); ax.axis("off")
tok_rows = []
for r, (label, text) in enumerate(TOK_SAMPLES):
    y = (len(TOK_SAMPLES) - r) * 2.2 - 0.9
    ps = pieces(text)
    tok_rows.append({"label": label, "text": text, "tokens": ps})
    ax.text(0, y + 0.75, f"{label}:  {len(text)} characters  ->  {len(ps)} tokens", fontsize=9, color=INK2)
    x = 0
    for i, p in enumerate(ps):
        shown = p.replace(" ", "␣")
        w = 1.25 * len(shown) + 1.6
        ax.add_patch(FancyBboxPatch((x, y - 0.45), w, 0.9, boxstyle="round,pad=0.02,rounding_size=0.25",
                                    fc="#cce3fd" if i % 2 == 0 else "#9dc8f7", ec="white", lw=1.5))
        ax.text(x + w / 2, y, shown, ha="center", va="center", fontsize=9.5, family="DejaVu Sans Mono")
        x += w + 0.4
ax.text(0, -0.2, "␣ = a space that belongs to the token.  <C8> <9D> = the two bytes of ȝ, a letter too rare to get its own token.",
        fontsize=8, color=INK2)
ax.set_title("How TinyChaucer's 8,192-token vocabulary cuts text into pieces", loc="left", fontsize=11)
save(fig, "01_tokens.png")
FACTS["token_samples"] = tok_rows

# chars per token over the whole corpus, and what padding would waste
text = CORPUS.read_text(encoding="utf-8")
ids_all = tok.encode(text)
FACTS["corpus_chars"] = len(text)
FACTS["corpus_tokens"] = len(ids_all)
FACTS["chars_per_token"] = round(len(text) / len(ids_all), 2)
paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
plens = [min(512, len(tok.encode(p)) + 1) for p in paras]
FACTS["paragraphs"] = len(paras)
FACTS["padding_waste_if_one_paragraph_per_block"] = round(1 - sum(plens) / (512 * len(plens)), 3)
FACTS["median_paragraph_tokens"] = sorted(plens)[len(plens) // 2]

# ---------------------------------------------------------------- 2. packing vs padding (real paragraph lengths)
sample = plens[200:208]
fig, axes = plt.subplots(2, 1, figsize=(9.5, 3.8), gridspec_kw={"height_ratios": [len(sample), 2]})
ax = axes[0]
for i, n in enumerate(sample):
    ax.barh(i, n, color=BLUE, height=0.7)
    ax.barh(i, 512 - n, left=n, color=SHADE, height=0.7, hatch="////", edgecolor="#cccccc", lw=0)
ax.set_xlim(0, 512); ax.invert_yaxis(); ax.set_yticks([]); style(ax, None)
title(ax, "Padding: one paragraph per 512-token example",
      f"Grey = padding the GPU still computes on. Over all {len(paras):,} paragraphs this would waste "
      f"{FACTS['padding_waste_if_one_paragraph_per_block']:.0%} of the compute.")
ax = axes[1]
x, row, colors = 0, 0, [BLUE, AQUA]
for i, n in enumerate(sample):
    left = n
    while left > 0:
        take = min(left, 512 - x)
        ax.barh(row, take, left=x, color=colors[i % 2], height=0.7, edgecolor="white", lw=1.5)
        x += take; left -= take
        if x >= 512:
            x, row = 0, row + 1
ax.set_xlim(0, 512); ax.invert_yaxis(); ax.set_yticks([]); style(ax, None)
ax.text(x + 6, row, "<- the next paragraph continues here", va="center", fontsize=8.5, color=INK2)
ax.set_xlabel("token position in the 512-token block")
title(ax, "Packing: the same text joined with <|endoftext|> and cut every 512 tokens (what TinyChaucer does)")
fig.tight_layout(h_pad=2)
save(fig, "02_packing.png")

# ---------------------------------------------------------------- 3. embeddings: nearest neighbours + 2-D map
E = model.model.embed_tokens.weight.detach()
En = torch.nn.functional.normalize(E, dim=-1)
neigh = {}
for w in [" seyde", " salt", " fader", " knyght", " love"]:
    i = tok.encode(w)[0]
    v, j = (En @ En[i]).topk(7)
    neigh[w.strip()] = [(tok.decode([int(k)]).strip(), round(float(x), 2)) for x, k in zip(v[1:], j[1:])]
FACTS["embedding_neighbours"] = neigh

groups = {
    "speech verbs": [" seyde", " seide", " sayde", " spak", " answerde", " cryde", " quod", " preyde"],
    "kitchen words": [" salt", " safroun", " sugur", " wyne", " brede", " flour", " pork", " broth"],
    "family": [" fader", " moder", " suster", " doghter", " Sone", " brother", " wif", " child"],
}
pts = {g: [(w, tok.encode(w)) for w in ws] for g, ws in groups.items()}
pts = {g: [(w, ids[0]) for w, ids in v if len(ids) == 1] for g, v in pts.items()}
allids = [i for v in pts.values() for _, i in v]
X = En[allids]
Xc = X - X.mean(0)
_, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
P = (Xc @ Vt[:2].T).numpy()
fig, ax = plt.subplots(figsize=(7.5, 5.2))
k, label_pts = 0, []
for (g, v), c in zip(pts.items(), [BLUE, ORANGE, AQUA]):
    xs, ys = P[k:k + len(v), 0], P[k:k + len(v), 1]
    ax.scatter(xs, ys, s=70, color=c, edgecolor="white", lw=2, label=g, zorder=3)
    for (w, _), x_, y_ in zip(v, xs, ys):
        label_pts.append((w.strip(), float(x_), float(y_)))
    k += len(v)
style(ax, "both"); ax.set_xticklabels([]); ax.set_yticklabels([])
fig.canvas.draw()
placed = []
for w, x_, y_ in label_pts:
    for dx, dy, ha in ((7, 3, "left"), (7, -11, "left"), (-7, 3, "right"), (-7, -11, "right"), (7, 13, "left"),
                       (-7, 13, "right"), (7, -21, "left"), (-7, -21, "right")):
        t = ax.annotate(w, (x_, y_), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=INK, ha=ha)
        bb = t.get_window_extent(fig.canvas.get_renderer()).expanded(1.05, 1.15)
        if not any(bb.overlaps(o) for o in placed):
            placed.append(bb); break
        t.remove()
ax.set_xlabel("direction 1 of 384 (PCA)"); ax.set_ylabel("direction 2 of 384 (PCA)")
ax.legend(frameon=False, loc="best")
title(ax, "TinyChaucer's learned word vectors, squashed from 384 numbers to 2",
      "Nobody told the model these groups exist: words used in similar places got similar vectors.")
save(fig, "03_embeddings.png")

# ---------------------------------------------------------------- 4. attention maps (real)
s = "Whan that Aprille with his shoures soote The droghte of March hath perced to the roote"
ids = tok(s, return_tensors="pt").input_ids
with torch.no_grad():
    att = model(ids, output_attentions=True).attentions
labels = [p.replace(" ", "") or "␣" for p in pieces(s)]
n = len(labels)
scores = {}
for L, a in enumerate(att):
    for h in range(a.shape[1]):
        m = a[0, h]
        scores[(L, h)] = {"prev": float(sum(m[t, t - 1] for t in range(1, n)) / (n - 1)),
                          "first": float(m[1:, 0].mean())}
prev_head = max(scores, key=lambda k: scores[k]["prev"])
first_head = max(scores, key=lambda k: scores[k]["first"])
FACTS["attention"] = {"prev_head": list(prev_head), "prev_score": round(scores[prev_head]["prev"], 2),
                      "first_head": list(first_head), "first_score": round(scores[first_head]["first"], 2)}
fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
for ax, (L, h), what in ((axes[0], prev_head, "looks at the previous token"),
                         (axes[1], first_head, "parks attention on the first token")):
    m = att[L][0, h].numpy().copy()
    m[torch.triu(torch.ones(n, n, dtype=torch.bool), 1).numpy()] = float("nan")
    cmap = SEQ.copy(); cmap.set_bad(SHADE)
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("...looks at this token (key)"); ax.set_ylabel("this token (query)...")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"Layer {L + 1}, head {h + 1}: {what}", loc="left", fontsize=10.5)
cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
cb.set_label("attention weight (each row sums to 1)", color=INK2); cb.outline.set_visible(False)
fig.suptitle("Two of TinyChaucer's 36 attention heads reading the opening of the General Prologue.  "
             "Grey = the future, hidden by the causal mask.", x=0.06, ha="left", fontsize=10.5, color=INK)
save(fig, "04_attention.png")

# ---------------------------------------------------------------- 5. logits -> probabilities, temperature
PROMPT = "And whan the knyght cam unto the"
pids = tok(PROMPT, return_tensors="pt").input_ids
with torch.no_grad():
    logits = model(pids).logits[0, -1]
FACTS["next_token_prompt"] = PROMPT
FACTS["logit_range"] = [round(float(logits.min()), 2), round(float(logits.max()), 2)]
top = logits.topk(10).indices
FACTS["next_token_top10"] = [(tok.decode([int(i)]), round(float(logits[i]), 2),
                              round(float(torch.softmax(logits, -1)[i]), 4)) for i in top]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
for ax, T in zip(axes, (0.5, 1.0, 1.5)):
    p = torch.softmax(logits / T, -1)
    vals = [float(p[i]) for i in top]
    ax.barh(range(10), vals, color=BLUE, height=0.7)
    for y, v in enumerate(vals):
        ax.text(v + 0.005, y, f"{v:.0%}" if v >= 0.01 else f"{v:.1%}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(10)); ax.set_yticklabels([repr(tok.decode([int(i)]))[1:-1] for i in top], fontsize=9)
    ax.invert_yaxis(); style(ax, "x"); ax.set_xlim(0, 0.95)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    rest = 1 - sum(vals)
    ax.set_title(f"temperature {T}" + ("  (the raw model)" if T == 1.0 else ""), loc="left", fontsize=10)
    ax.text(0.98, 0.02, f"all other 8,182 tokens: {rest:.0%}", transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
fig.suptitle(f"Next-token probabilities after “{PROMPT}”", x=0.06, ha="left", fontsize=11)
fig.tight_layout()
save(fig, "05_next_token.png")

# ---------------------------------------------------------------- 6. activation functions
xs = torch.linspace(-4, 4, 400)
fig, ax = plt.subplots(figsize=(7, 4))
for name, f, c in (("ReLU (2012-era)", torch.relu, INK2), ("GELU (GPT-2, BERT)", torch.nn.functional.gelu, ORANGE),
                   ("SiLU / Swish (Llama, TinyChaucer)", torch.nn.functional.silu, BLUE)):
    ys = f(xs)
    ax.plot(xs, ys, color=c, lw=2, label=name)
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.axhline(0, color="#bbbbbb", lw=0.8); ax.axvline(0, color="#bbbbbb", lw=0.8)
style(ax, "y"); ax.set_xlim(-4, 4); ax.set_xlabel("what the neuron adds up (x)"); ax.set_ylabel("what it passes on")
title(ax, "Three activation functions: the 'bend' that lets a network learn curves",
      "SiLU is smooth and lets a little negative signal through, which trains a bit better than ReLU's hard corner.")
save(fig, "06_activations.png")

# ---------------------------------------------------------------- 7. a real MLP neuron
acts = {}
for L, layer in enumerate(model.model.layers):
    layer.mlp.down_proj.register_forward_hook(lambda m, i, o, L=L: acts.__setitem__(L, i[0].detach()))
starts = random.Random(0).sample(range(0, len(ids_all) - 256), 600)
NL, NN = 3, 609  # found by searching every MLP neuron for the one most selective for speech verbs
recs = []
with torch.no_grad():
    for st in starts:
        x = torch.tensor([ids_all[st:st + 256]])
        model(x)
        a = acts[NL][0, :, NN]
        for t in range(256):
            recs.append((float(a[t]), st + t))
recs.sort(reverse=True)
seen, contexts = set(), []
for v, pos in recs:
    if any(abs(pos - q) < 20 for q in seen):
        continue
    seen.add(pos)
    left = tok.decode(ids_all[max(0, pos - 8):pos]).replace("\n", " / ")
    word = tok.decode([ids_all[pos]])
    right = tok.decode(ids_all[pos + 1:pos + 5]).replace("\n", " / ")
    contexts.append({"activation": round(v, 2), "left": left[-45:], "token": word, "right": right})
    if len(contexts) == 12:
        break
allv = torch.tensor([v for v, _ in recs])
FACTS["neuron"] = {"layer": NL + 1, "index": NN, "top_contexts": contexts,
                   "median_activation": round(float(allv.median()), 3),
                   "share_of_tokens_above_1": round(float((allv > 1).float().mean()), 4)}

# ---------------------------------------------------------------- 8. parameter budget (real)
emb = model.model.embed_tokens.weight.numel()
att_p = sum(p.numel() for l in model.model.layers for n_, p in l.self_attn.named_parameters())
mlp_p = sum(p.numel() for l in model.model.layers for n_, p in l.mlp.named_parameters())
norm_p = sum(p.numel() for n_, p in model.named_parameters() if "norm" in n_)
total = sum(p.numel() for p in model.parameters())
FACTS["params"] = {"total": total, "embedding_tied": emb, "attention": att_p, "mlp": mlp_p, "norms": norm_p}
fig, ax = plt.subplots(figsize=(8, 2.8))
rows = [("MLP / feed-forward (6 layers)", mlp_p), ("Token embeddings (shared with the output layer)", emb),
        ("Attention (6 layers)", att_p), ("RMSNorm scales", norm_p)]
for y, (name, v) in enumerate(rows):
    ax.barh(y, v, color=BLUE, height=0.6)
    ax.text(v + total * 0.01, y, f"{v / 1e6:.2f}M  ({v / total:.0%})" if v > 1e5 else f"{v:,}  (<0.1%)",
            va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
ax.set_xlim(0, mlp_p * 1.3); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.0f}M"))
style(ax, "x")
title(ax, f"Where TinyChaucer's {total:,} parameters live")
save(fig, "08_params.png")

# ---------------------------------------------------------------- 9. learning-rate schedules
lr = LOG5["lr_trace"]
S, W = len(lr), LOG5["warmup_steps"]
peak = LOG5["max_lr"]
cos = [peak * s / W if s < W else peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - W) / (S - W)))) for s in range(S)]
const = [peak * min(1, s / W) for s in range(S)]
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.axvspan(W + LOG5["stable_steps"], S, color=SHADE, lw=0, zorder=0)
for ys, name, c in ((const, "constant (after warmup)", INK2), (cos, "cosine decay (common alternative)", ORANGE),
                    (lr, "Warmup-Stable-Decay (TinyChaucer, logged)", BLUE)):
    ax.plot(range(1, S + 1), ys, color=c, lw=2)
ax.text(S * 0.2, peak * 1.03, "Warmup-Stable-Decay (TinyChaucer, logged)", color=INK, fontsize=9)
ax.text(S * 0.62, cos[int(S * 0.62)] - peak * 0.12, "cosine (common alternative)", color=INK, fontsize=9)
ax.text(S * 0.93, peak * 1.03, "constant", color=INK, fontsize=9, ha="center")
ax.text(W / 2, peak * 0.5, "warmup", rotation=72, fontsize=9, color=INK2, ha="center")
ax.text(W + LOG5["stable_steps"] + 12, peak * 0.6, "decay", fontsize=9, color=INK2)
style(ax); ax.set_xlim(0, S); ax.set_ylim(0, peak * 1.15)
ax.set_xlabel("training step"); ax.set_ylabel("learning rate")
title(ax, "Learning-rate schedules over TinyChaucer's 1,360 steps")
save(fig, "09_lr_schedules.png")

# ---------------------------------------------------------------- 10. the real loss curve (5 epochs)
log = LOG5["log"]
st = [r["step"] for r in log]
d0 = W + LOG5["stable_steps"]
val_at_decay = [r for r in log if r["step"] <= d0][-1]
FACTS["val_loss_at_decay_start"] = round(val_at_decay["val_loss"], 3)
FACTS["val_loss_final"] = round(log[-1]["val_loss"], 3)
FACTS["val_ppl_final"] = round(log[-1]["val_ppl"], 1)
FACTS["random_guess_loss"] = round(math.log(V), 3)
FACTS["train_seconds"] = LOG5["train_seconds"]
FACTS["tokens_seen"] = LOG5["total_steps"] * LOG5["batch_size"] * LOG5["block_size"]
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.axvspan(d0, S, color=SHADE, lw=0, zorder=0)
ax.axhline(math.log(V), color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(S, math.log(V) + 0.12, f"random guessing over 8,192 tokens = ln 8192 = {math.log(V):.2f}",
        ha="right", fontsize=8.5, color=INK2)
ax.plot(st, [r["train_loss"] for r in log], color=BLUE, lw=2, marker="o", ms=3)
ax.plot(st, [r["val_loss"] for r in log], color=ORANGE, lw=2, marker="o", ms=3)
ax.text(st[-1] + 12, log[-1]["train_loss"] - 0.08, f"train {log[-1]['train_loss']:.2f}", fontsize=9, va="center")
ax.text(st[-1] + 12, log[-1]["val_loss"] + 0.08, f"validation {log[-1]['val_loss']:.2f}", fontsize=9, va="center")
ax.text(d0 + 8, 8.3, "decay", fontsize=9, color=INK2)
for e in range(1, LOG5["epochs"]):
    ax.axvline(e * S / LOG5["epochs"], color=GRID, lw=0.8, zorder=0)
style(ax); ax.set_xlim(0, S * 1.13); ax.set_ylim(3, 9.6)
ax.set_xlabel("training step  (thin lines = epoch boundaries)"); ax.set_ylabel("cross-entropy loss (lower is better)")
title(ax, f"The published run: {LOG5['total_steps']:,} steps, {LOG5['train_seconds']:.0f} seconds on a Colab L4",
      f"Validation loss {val_at_decay['val_loss']:.2f} -> {log[-1]['val_loss']:.2f} during the last 15% (decay), "
      f"perplexity {log[-1]['val_ppl']:.1f}.")
save(fig, "10_loss_5ep.png")

# ---------------------------------------------------------------- 11. overfitting (10-epoch run)
log10 = LOG10["log"]
S10 = LOG10["total_steps"]
best = min(log10, key=lambda r: r["val_loss"])
FACTS["e10"] = {"best_val": round(best["val_loss"], 3), "best_step": best["step"], "best_epoch": best["epoch"],
                "final_val": round(log10[-1]["val_loss"], 3), "final_train": round(log10[-1]["train_loss"], 3)}
fig, ax = plt.subplots(figsize=(9, 4.6))
st10 = [r["step"] for r in log10]
ax.plot(st10, [r["train_loss"] for r in log10], color=BLUE, lw=2)
ax.plot(st10, [r["val_loss"] for r in log10], color=ORANGE, lw=2)
ax.scatter([best["step"]], [best["val_loss"]], s=60, color=ORANGE, edgecolor="white", lw=2, zorder=4)
ax.annotate(f"best validation {best['val_loss']:.2f}\n(epoch {best['epoch']})", (best["step"], best["val_loss"]),
            xytext=(0, 22), textcoords="offset points", fontsize=9, ha="center")
ax.text(st10[-1] + 20, log10[-1]["train_loss"], f"train {log10[-1]['train_loss']:.2f}", fontsize=9, va="center")
ax.text(st10[-1] + 20, log10[-1]["val_loss"], f"validation {log10[-1]['val_loss']:.2f}", fontsize=9, va="center")
for e in range(1, LOG10["epochs"]):
    ax.axvline(e * S10 / LOG10["epochs"], color=GRID, lw=0.8, zorder=0)
style(ax); ax.set_xlim(0, S10 * 1.15); ax.set_ylim(2, 6)
ax.set_xlabel("training step  (thin lines = epoch boundaries)"); ax.set_ylabel("cross-entropy loss")
ax.legend(["train loss", "validation loss"], frameon=False, loc="upper right")
title(ax, "Training for 10 epochs instead of 5: the model starts memorising",
      "Train loss keeps falling, validation loss stops improving: the gap is overfitting.")
save(fig, "11_overfitting.png")

# ---------------------------------------------------------------- 12. gradient norm and clipping
fig, ax = plt.subplots(figsize=(8.5, 3.4))
ax.plot(st, [r["grad_norm"] for r in log], color=BLUE, lw=2, marker="o", ms=3)
ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(S, 1.03, "clip threshold 1.0: longer gradients are shrunk to this length", ha="right", fontsize=8.5, color=INK2, va="bottom")
style(ax); ax.set_xlim(0, S); ax.set_ylim(0, max(1.3, max(r["grad_norm"] for r in log) * 1.15))
ax.set_xlabel("training step"); ax.set_ylabel("gradient length (norm)")
title(ax, "How big each gradient step was (measured every 50 steps)")
save(fig, "12_grad_norm.png")
FACTS["grad_norm_logged_max"] = round(max(r["grad_norm"] for r in log), 2)


# ---------------------------------------------------------------- 13. toy gradient descent animation
def fig_to_img(fig):
    buf = io.BytesIO()
    with plt.rc_context({"savefig.bbox": "standard"}):  # every frame must be the same size
        fig.savefig(buf, format="png", dpi=100)
    plt.close(fig); buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128)


f_loss = lambda w: 0.5 * (w - 3) ** 2 + 0.4
g_loss = lambda w: (w - 3)
runs = [(0.1, "0.1: too small, crawls"), (0.7, "0.7: about right"), (2.05, "2.05: too big, blows up")]
paths = []
for lr_, _ in runs:
    w, p = -1.0, [-1.0]
    for _ in range(14):
        w = w - lr_ * g_loss(w); p.append(w)
    paths.append(p)
frames = []
grid_w = torch.linspace(-3, 9, 200)
for k in range(15):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (lr_, name), p in zip(axes, runs, paths):
        ax.plot(grid_w, f_loss(grid_w), color=BLUE, lw=2)
        trail = p[:k + 1]
        ax.plot(trail, [f_loss(torch.tensor(x)) for x in trail], color=ORANGE, lw=1, alpha=0.6)
        wk = max(-3, min(9, p[k]))
        ax.scatter([wk], [f_loss(torch.tensor(wk))], s=90, color=ORANGE, edgecolor="white", lw=2, zorder=4)
        ax.set_ylim(0, 19); ax.set_xlim(-3, 9); style(ax)
        ax.set_title(f"learning rate {name}", loc="left", fontsize=10)
        ax.set_xlabel("weight w")
        ax.text(0.97, 0.92, f"step {k}", transform=ax.transAxes, ha="right", fontsize=9, color=INK2)
    axes[0].set_ylabel("loss")
    fig.suptitle("Toy example (one weight, bowl-shaped loss): w <- w - learning_rate x slope", x=0.05, ha="left", fontsize=11)
    fig.tight_layout()
    frames.append(fig_to_img(fig))
frames[0].save(OUT / "13_gradient_descent.gif", save_all=True, append_images=frames[1:],
               duration=[700] * 14 + [2500], loop=0)
print("wrote 13_gradient_descent.gif")

# ---------------------------------------------------------------- 14. RoPE picture (toy)
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.2))
for ax, (theta, name) in zip(axes, ((0.9, "a fast-turning pair of numbers"), (0.15, "a slow-turning pair"))):
    for pos in range(6):
        a = pos * theta
        c = RAMP[2 + pos]
        ax.annotate("", xy=(math.cos(a), math.sin(a)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        ax.text(1.13 * math.cos(a), 1.13 * math.sin(a), f"pos {pos}", ha="center", va="center", fontsize=8.5)
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(name, fontsize=10)
fig.suptitle("Toy picture of RoPE: the same vector, rotated by an angle that grows with its position", fontsize=11)
save(fig, "14_rope.png")

# ---------------------------------------------------------------- 15. generation animation (real model)
PROMPT_G = "Whan that Aprille with his shoures soote"
GEN_SEED = int(__import__("os").environ.get("GEN_SEED", 3))
g = torch.Generator().manual_seed(GEN_SEED)
ids_g = tok(PROMPT_G, return_tensors="pt").input_ids
frames, steps = [], []
T_GEN = 0.8
for step in range(26):
    with torch.no_grad():
        lg = model(ids_g).logits[0, -1]
    p = torch.softmax(lg / T_GEN, -1)
    topv, topi = p.topk(6)
    nxt = int(torch.multinomial(p, 1, generator=g))
    steps.append({"text": tok.decode(ids_g[0]), "cands": [(tok.decode([int(i)]), float(v)) for v, i in zip(topv, topi)],
                  "pick": tok.decode([nxt]), "pick_p": float(p[nxt]), "pick_in_top": nxt in topi.tolist()})
    ids_g = torch.cat([ids_g, torch.tensor([[nxt]])], 1)
FACTS["generation_gif_text"] = tok.decode(ids_g[0])
FACTS["generation_seed"] = GEN_SEED
for k, s_ in enumerate(steps):
    fig = plt.figure(figsize=(9, 5))
    axt = fig.add_axes([0.04, 0.55, 0.92, 0.38]); axt.axis("off")
    shown = s_["text"]
    body = "\n".join(textwrap.fill(line, 70) for line in shown.split("\n"))
    axt.text(0, 1, body + "▌", va="top", fontsize=11, family="DejaVu Sans Mono", color=INK)
    axt.set_title(f"TinyChaucer writing, one token at a time (temperature {T_GEN}, step {k + 1})",
                  loc="left", fontsize=11)
    ax = fig.add_axes([0.25, 0.08, 0.68, 0.38])
    names = [repr(c)[1:-1] for c, _ in s_["cands"]]
    vals = [v for _, v in s_["cands"]]
    cols = [ORANGE if c == s_["pick"] else BLUE for c, _ in s_["cands"]]
    ax.barh(range(6), vals, color=cols, height=0.65)
    ax.set_yticks(range(6)); ax.set_yticklabels(names, family="DejaVu Sans Mono", fontsize=10); ax.invert_yaxis()
    for y, v in enumerate(vals):
        ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=9, color=INK2)
    ax.set_xlim(0, 1); style(ax, "x")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    pick = repr(s_["pick"])[1:-1]
    ax.set_title(f"top-6 candidates for the next token; orange = the one sampled" +
                 ("" if s_["pick_in_top"] else f"  (picked '{pick}', {s_['pick_p']:.1%}, not in the top 6)"),
                 loc="left", fontsize=9.5, color=INK2)
    frames.append(fig_to_img(fig))
frames[0].save(OUT / "15_generation.gif", save_all=True, append_images=frames[1:],
               duration=[900] * (len(frames) - 1) + [3500], loop=0)
print("wrote 15_generation.gif")

(OUT / "facts.json").write_text(json.dumps(FACTS, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote facts.json")
