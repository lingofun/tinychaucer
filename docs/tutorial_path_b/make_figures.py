"""Builds the figures in docs/tutorial_path_b/README.md from Path B's real results.

    python docs/tutorial_path_b/make_figures.py      # needs transformers, matplotlib, pillow, requests, numpy

Sources: path_b/results/run2/eval.json (the published run: metrics and all 67 held-out answers after every stage),
path_b/results/run1/eval.json (the first run and its DPO retries), path_b/data/qa/ (the training data), the Qwen2.5
tokenizer, the base model's embedding table (only that tensor is downloaded, by byte range), and
figures/thinking_test.json (written by thinking_test.py). Memory sizes in 04_memory.png are estimates and say so.
"""
import io
import json
import math
import re
import struct
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
RUN1 = json.loads((ROOT / "path_b/results/run1/eval.json").read_text(encoding="utf-8"))
RUN2 = json.loads((ROOT / "path_b/results/run2/eval.json").read_text(encoding="utf-8"))
THINK = json.loads((OUT / "thinking_test.json").read_text(encoding="utf-8"))
SFT = [json.loads(l) for l in open(ROOT / "path_b/data/qa/sft_train.jsonl", encoding="utf-8")]
BASE = "Qwen/Qwen2.5-1.5B"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
GOOD, BAD = "#0aac23", "#ec4647"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})
FACTS = {}
STAGES = [("base", "base"), ("cpt", "+ CPT"), ("sft", "+ SFT"), ("dpo", "+ DPO")]


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def fig_to_img(fig):
    buf = io.BytesIO()
    with plt.rc_context({"savefig.bbox": "standard"}):  # every frame the same size
        fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64)


# ---------------------------------------------------------------- 1. metrics after every stage (run 2)
R = RUN2["results"]
panels = [("heldout_ppl", "Perplexity on unseen\nMiddle English passages", "lower = knows the language better", "{:.0f}"),
          ("me_markers", "Share of answer words that\nare distinctly Middle English", "reference answers: 0.40", "{:.2f}"),
          ("modern_rate", "Answers containing a\nmodern word (phone, vitamin...)", "", "{:.0%}"),
          ("stopped", "Answers that end\non their own", "", "{:.0%}"),
          ("prefers_me_over_modern", "Prefers the Middle English\nanswer over a modern one", "", "{:.0%}")]
fig, axes = plt.subplots(1, 5, figsize=(15, 3.6))
for ax, (key, ttl, note, fmt) in zip(axes, panels):
    vals = [R[s][key] for s, _ in STAGES]
    bars = ax.bar([l for _, l in STAGES], vals, color=BLUE, width=0.62)
    for b, v in zip(bars, vals):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=9)
    if key == "me_markers":
        ax.axhline(RUN2["reference"]["me_markers"], color=INK2, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.set_title(ttl, loc="left", fontsize=9.5)
    if note:
        ax.text(0, -0.2, note, transform=ax.transAxes, fontsize=8, color=INK2)
    style(ax); ax.margins(y=0.18); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
fig.suptitle("What each training stage changed (Qwen2.5-1.5B, 67 held-out questions, 166 held-out passages)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
save(fig, "01_stages.png")
FACTS["run2"] = {s: R[s] for s, _ in STAGES}
FACTS["reference"] = RUN2["reference"]

# ---------------------------------------------------------------- 2. one question, four stages (GIF)
QI = 9
q = RUN2["questions"][QI]
FACTS["stage_answers"] = {"question": q, **{s: RUN2["samples"][s][QI] for s, _ in STAGES}}
captions = {"base": "The base model has never been taught to answer: it continues the text with more questions.",
            "cpt": "After reading Middle English: still no answer, but the words start to change.",
            "sft": "After 945 example answers: it answers, in Middle English, and stops.",
            "dpo": "After learning which of two answers is better: more Middle English words."}
frames = []
for s, label in STAGES:
    fig = plt.figure(figsize=(9, 4.6))
    ax = fig.add_axes([0.03, 0.03, 0.94, 0.94]); ax.axis("off")
    ax.text(0, 0.98, "Question (never seen in training):", fontsize=9.5, color=INK2, va="top")
    ax.text(0, 0.92, textwrap.fill(q, 85), fontsize=11, va="top")
    x = 0
    for s2, l2 in STAGES:
        on = s2 == s
        ax.add_patch(FancyBboxPatch((x, 0.74), 0.13, 0.07, boxstyle="round,pad=0.005,rounding_size=0.015",
                                    fc=BLUE if on else SHADE, ec="none", transform=ax.transAxes))
        ax.text(x + 0.065, 0.775, l2, ha="center", va="center", fontsize=10, color="white" if on else INK2,
                transform=ax.transAxes)
        x += 0.15
    ans = RUN2["samples"][s][QI].strip() or "(empty)"
    body = textwrap.fill(ans.replace("\n", " "), 92)
    body = "\n".join(body.split("\n")[:8]) + ("..." if len(body.split("\n")) > 8 else "")
    ax.text(0, 0.68, body, fontsize=10, va="top", family=["DejaVu Sans Mono", "Noto Sans CJK SC", "Noto Sans CJK TC"],
            color=INK)  # the base model's real output includes a stray Chinese character
    ax.text(0, 0.02, captions[s], fontsize=9.5, color=INK2, style="italic")
    frames.append(fig_to_img(fig))
frames[0].save(OUT / "02_stage_answers.gif", save_all=True, append_images=frames[1:], duration=4500, loop=0)
print("wrote 02_stage_answers.gif")

# ---------------------------------------------------------------- 3. LoRA picture with the real shapes
H, RANK = 1536, 16
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]; ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
ax.add_patch(Rectangle((2, 8), 40, 40, fc="#d9d9d9", ec="white"))
ax.text(22, 28, f"W\n{H:,} × {H:,}\n{H * H:,} numbers\nfrozen (4-bit)", ha="center", va="center", fontsize=10)
ax.text(46, 28, "+", fontsize=22, ha="center", va="center")
ax.add_patch(Rectangle((50, 8), 40 * RANK / 160 + 1.2, 40, fc=BLUE, ec="white"))
ax.text(52.5, 4, f"B\n{H:,}×{RANK}", ha="center", va="top", fontsize=9)
ax.text(57, 28, "×", fontsize=16, ha="center", va="center")
ax.add_patch(Rectangle((60, 25.5), 36, 40 * RANK / 160 + 1.2, fc=BLUE, ec="white"))
ax.text(78, 33, f"A   {RANK}×{H:,}", ha="center", va="bottom", fontsize=9)
ax.text(73, 15, f"trained: {2 * H * RANK:,} numbers\n({2 * H * RANK / (H * H):.1%} of W)", ha="center", fontsize=10)
ax.set_title("LoRA on one attention matrix (q_proj) of Qwen2.5-1.5B", loc="left", fontsize=10.5)
ax = axes[1]
total, trainable = 1_562_179_072, 18_464_768
FACTS["lora"] = {"trainable": trainable, "total": total, "base": total - trainable, "share": trainable / total}
ax.barh([1, 0], [total - trainable, trainable], color=["#d9d9d9", BLUE], height=0.55)
ax.set_yticks([1, 0]); ax.set_yticklabels(["frozen base model", "LoRA adapters (trained)"])
ax.text(total - trainable, 1, f"  {(total - trainable) / 1e9:.2f}B", va="center", fontsize=9)
ax.text(trainable, 0, f"  {trainable / 1e6:.1f}M  ({trainable / total:.2%})", va="center", fontsize=9)
ax.set_xlim(0, total * 1.25); ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5e8))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e9:.1f}B"))
style(ax, "x")
ax.set_title("Across all 28 layers × 7 matrices (r = 16)", loc="left", fontsize=10.5)
fig.tight_layout()
save(fig, "03_lora.png")

# ---------------------------------------------------------------- 4. memory: why QLoRA fits (estimates)
base_params = total - trainable
emb_params = 151_936 * 1536
gb = lambda b: b / 1e9
full = base_params * 16  # mixed-precision Adam: bf16 weight + bf16 grad + fp32 master + 2 fp32 moments ~= 16 bytes
qlora_w = emb_params * 2 + (base_params - emb_params) * (4.127 / 8)  # embeddings stay 16-bit; NF4 + double quant
qlora_opt = trainable * 16
rows = [("Full fine-tuning\n(every weight trained, Adam)", gb(full), "#d9d9d9"),
        ("Weights only, 16-bit\n(just to run it)", gb(base_params * 2), "#d9d9d9"),
        ("QLoRA: 4-bit weights\n+ adapters and their Adam state", gb(qlora_w + qlora_opt), BLUE)]
FACTS["memory_gb"] = {"full_ft": round(gb(full), 1), "bf16_weights": round(gb(base_params * 2), 1),
                      "qlora_weights": round(gb(qlora_w), 2), "qlora_adapter_opt": round(gb(qlora_opt), 2)}
fig, ax = plt.subplots(figsize=(9, 3.2))
for y, (name, v, c) in enumerate(rows):
    ax.barh(y, v, color=c, height=0.55)
    ax.text(v + 0.3, y, f"≈ {v:.1f} GB", va="center", fontsize=9.5)
ax.axvline(24, color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(23.8, 1.0, "an L4 GPU\nhas 24 GB", fontsize=8.5, color=INK2, va="center", ha="right")
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
ax.set_xlim(0, 30); ax.set_xlabel("GB of GPU memory (estimate; activations come on top)")
style(ax, "x")
ax.set_title("Memory for Qwen2.5-1.5B's numbers, three ways", loc="left", fontsize=11)
save(fig, "04_memory.png")

# ---------------------------------------------------------------- 5. chat template + loss mask (real tokens)
tok = AutoTokenizer.from_pretrained(BASE)
ex = min(SFT, key=lambda r: len(r["prompt"][1]["content"]) + len(r["completion"][0]["content"]))
prompt = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
completion = ex["completion"][0]["content"] + "<|im_end|>"
p_ids = tok(prompt, add_special_tokens=False).input_ids
c_ids = tok(completion, add_special_tokens=False).input_ids
FACTS["chat_example"] = {"prompt_tokens": len(p_ids), "answer_tokens": len(c_ids), "prompt": prompt,
                         "completion": completion}
FACTS["think_tokens_in_qwen25_vocab"] = [t for t in ("<think>", "</think>") if t in tok.get_vocab()]
pieces = [(tok.decode([i]), False) for i in p_ids] + [(tok.decode([i]), True) for i in c_ids]
fig = plt.figure(figsize=(12, 7.6))
ax = fig.add_axes([0.01, 0.01, 0.98, 0.9]); ax.axis("off"); ax.set_xlim(0, 120); ax.set_ylim(0, 40)
x, y = 0, 38.5
for p, trained in pieces:
    for k, part in enumerate(p.split("\n")):
        if k > 0:
            x, y = 0, y - 2.3
        if not part:
            continue
        shown = part.replace(" ", "·")
        w = 0.95 * len(shown) + 0.9
        if x + w > 120:
            x, y = 0, y - 2.3
        ax.add_patch(FancyBboxPatch((x, y - 0.85), w, 1.7, boxstyle="round,pad=0.02,rounding_size=0.3",
                                    fc="#9dc8f7" if trained else "#e6e6e6", ec="white", lw=1.2))
        ax.text(x + w / 2, y, shown, ha="center", va="center", fontsize=8, family="DejaVu Sans Mono",
                color=INK if trained else INK2)
        x += w + 0.25
ax.set_ylim(y - 1.5, 40)
fig.set_size_inches(12, 7.6 * (41.5 - y) / 40)
fig.suptitle(f"One real training example as Qwen sees it: {len(p_ids)} prompt tokens (grey, not trained on), "
             f"{len(c_ids)} answer tokens (blue, trained on)", x=0.01, ha="left", fontsize=11)
save(fig, "05_chat_template.png")


# ---------------------------------------------------------------- 6. the <|im_end|> bug: embedding norms of the base model
def fetch_embeddings(repo=BASE, name="model.embed_tokens.weight"):
    cache = Path.home() / ".cache" / "tinychaucer_tutorial" / "qwen25_embed.npy"
    if cache.exists():
        return np.load(cache)
    url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
    head = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=60).content
    n = struct.unpack("<Q", head)[0]
    meta = json.loads(requests.get(url, headers={"Range": f"bytes=8-{7 + n}"}, timeout=60).content)
    info = meta[name]
    a, b = info["data_offsets"]
    raw = requests.get(url, headers={"Range": f"bytes={8 + n + a}-{8 + n + b - 1}"}, timeout=600).content
    assert info["dtype"] == "BF16" and len(raw) == b - a
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    arr = u16.view(np.float32).reshape(info["shape"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    return arr


E = fetch_embeddings()
norms = np.linalg.norm(E[: len(tok)], axis=1)
ie, eot = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
FACTS["embedding_norms"] = {"mean": round(float(norms.mean()), 3), "im_end": round(float(norms[ie]), 3),
                            "endoftext": round(float(norms[eot]), 3),
                            "share_below_im_end": round(float((norms < norms[ie]).mean()), 4),
                            "tokens_within_0.02_of_im_end": int((abs(norms - norms[ie]) < 0.02).sum())}
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.hist(norms, bins=120, color=BLUE)
for v, name, dy in ((norms[ie], "<|im_end|>  (ends a chat turn)", 0.92), (norms[eot], "<|endoftext|>", 0.78)):
    ax.axvline(v, color=ORANGE, lw=2)
    ax.text(v + 0.02, ax.get_ylim()[1] * dy, f"{name}\nlength {v:.2f}", fontsize=9, va="top")
style(ax)
ax.set_xlabel("length (norm) of the token's embedding vector"); ax.set_ylabel("number of tokens")
near = int((abs(norms - norms[ie]) < 0.02).sum())
ax.set_title(f"Qwen2.5-1.5B base: <|im_end|> sits in the spike of {near:,} barely-trained tokens "
             f"(mean length {norms.mean():.2f})", loc="left", fontsize=11)
save(fig, "06_im_end_norm.png")

# ---------------------------------------------------------------- 7. DPO settings (run 1 and its retries)
R1 = RUN1["results"]
settings = [("SFT\n(before DPO)", None, R1["sft"]),
            ("DPO\nlr 5e-5\n(the guide)", R1["dpo_trainer_eval"], R1["dpo"]),
            ("DPO\nlr 5e-6", R1["dpo_lr5e-6_trainer_eval"], R1["dpo_lr5e-6"]),
            ("DPO + SFT term\nlr 2e-5\n(published)", R1["dpo_rpo_lr2e-5_trainer_eval"], R1["dpo_rpo_lr2e-5"])]
fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
for ax, (ttl, get, fmt) in zip(axes, [
        ("Reward margin (how far apart DPO pushed\nchosen and rejected answers)", lambda t, r: t["eval_rewards/margins"] if t else 0, "{:.1f}"),
        ("Perplexity on unseen Middle English\n(lower is better)", lambda t, r: r["heldout_ppl"], "{:.0f}"),
        ("Share of distinctly Middle English\nwords in answers", lambda t, r: r["me_markers"], "{:.2f}")]):
    vals = [get(t, r) for _, t, r in settings]
    cols = [INK2 if i == 0 else (ORANGE if i == 1 else BLUE) for i in range(len(vals))]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62)
    for b, v, (_, t, _) in zip(bars, vals, settings):
        ax.annotate("n/a" if (t is None and "margin" in ttl) else fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels([s for s, _, _ in settings], fontsize=8.5)
    ax.set_title(ttl, loc="left", fontsize=9.5); style(ax); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.margins(y=0.18)
fig.suptitle("Run 1: the guide's DPO setting (orange) over-optimised; perplexity more than doubled",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
save(fig, "07_dpo_settings.png")


# ---------------------------------------------------------------- 8. thinking test grid
def final_answer(text):
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if boxed:
        return boxed[-1]
    bold = re.findall(r"\*\*([^*]+)\*\*", text)
    return bold[-1] if bold else ""


def correct(text, gold):
    fa = final_answer(text).replace("\\dfrac{3}{2}", "1.5").replace("\\frac{3}{2}", "1.5")
    fa = re.sub(r"\\text\{[^}]*\}", "", fa)
    if gold == "11 April":
        return bool(re.search(r"\b11\b|eleventh|elleventhe", fa, re.I))
    return bool(re.search(rf"(?<![\d.]){re.escape(gold)}(?![\d.])", fa))


SHORT = ["Pilgrim: 12 miles a day for 7 days? (Middle English)", "3 loaves, give half away? (Middle English)",
         "Easter on 4 April: date of the next Sunday? (Middle English)", "3 loaves, give half away? (modern English)",
         "5 millers, 5 bushels, 5 hours; 100 millers? (modern English)"]
cols = [("assistant", "TinyChaucer Assistant\n(no thinking)"), ("qwen3_no_think", "Qwen3-1.7B\nthinking off"),
        ("qwen3_think", "Qwen3-1.7B\nthinking on")]
grid = []
for r in THINK:
    row = []
    for k, _ in cols:
        t = r[k]
        ok = correct(t["answer"], r["gold"]) if k != "assistant" else False
        fa = final_answer(t["answer"]) if k != "assistant" else "no number given"
        row.append({"ok": ok, "final": fa, "tokens": t["tokens"], "think_words": len(t["thinking"].split()),
                    "seconds": t["seconds"]})
    grid.append(row)
FACTS["thinking_grid"] = [{"question": r["question"], "gold": r["gold"], **{k: g for (k, _), g in zip(cols, row)}}
                          for r, row in zip(THINK, grid)]
CW = 1.35
fig, ax = plt.subplots(figsize=(15, 4.6))
ax.set_xlim(0, 2.6 + 3 * CW); ax.set_ylim(len(grid) + 0.9, -0.1); ax.axis("off")
for j, (_, name) in enumerate(cols):
    ax.text(2.6 + j * CW + CW / 2, 0.35, name, ha="center", va="center", fontsize=10)
for i, (r, row) in enumerate(zip(THINK, grid)):
    yy = i + 1.25
    ax.text(0, yy, SHORT[i], va="center", fontsize=9.5)
    ax.text(0, yy + 0.3, f"right answer: {r['gold']}", va="center", fontsize=8.5, color=INK2)
    for j, c in enumerate(row):
        x0 = 2.6 + j * CW
        ax.add_patch(FancyBboxPatch((x0 + 0.04, yy - 0.42), CW - 0.08, 0.84, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="#e3f5e6" if c["ok"] else "#fbe3e3", ec="white"))
        mark = "✓ right" if c["ok"] else "✗ wrong"
        fa = c["final"].replace("\\dfrac{3}{2}", "3/2").replace("\\text{ hours}", "")
        ax.text(x0 + CW / 2, yy - 0.17, f"{mark}: {fa[:22]}", ha="center", va="center", fontsize=9,
                color=GOOD if c["ok"] else BAD, fontweight="bold")
        extra = f"thought {c['think_words']:,} words, " if c["think_words"] else ""
        ax.text(x0 + CW / 2, yy + 0.18, f"{extra}{c['tokens']:,} tokens", ha="center", va="center", fontsize=8.5, color=INK2)
ax.set_title("Same questions, greedy decoding, run locally with Ollama", loc="left", fontsize=11)
save(fig, "08_thinking_grid.png")

# ---------------------------------------------------------------- 9. thinking animation (millers question)
mill = THINK[4]
thinking = mill["qwen3_think"]["thinking"].strip()
lines = textwrap.wrap(thinking.replace("\n", " "), 88)
frames, durs = [], []


def frame(title, sub, body_lines, body_color, answer=None, answer_ok=None):
    fig = plt.figure(figsize=(9, 5))
    ax = fig.add_axes([0.03, 0.03, 0.94, 0.94]); ax.axis("off")
    ax.text(0, 1, "Q: If 5 millers grind 5 bushels of wheat in 5 hours, how many hours do 100 millers need\n"
                  "    to grind 100 bushels?   (right answer: 5)", fontsize=10, va="top", family="DejaVu Sans Mono")
    ax.text(0, 0.86, title, fontsize=11, va="top", fontweight="bold")
    ax.text(0, 0.8, sub, fontsize=9, va="top", color=INK2)
    ax.text(0, 0.73, "\n".join(body_lines), fontsize=8.6, va="top", family="DejaVu Sans Mono", color=body_color)
    if answer:
        ax.text(0, 0.06, answer, fontsize=12, fontweight="bold", color=GOOD if answer_ok else BAD)
    frames.append(fig_to_img(fig))


asst = textwrap.wrap(mill["assistant"]["answer"].replace("\n", " "), 88)[:7]
frame("TinyChaucer Assistant (cannot think)", f"answers at once: {mill['assistant']['tokens']} tokens",
      asst, INK, "✗ no number at all: it writes about flour and wood", False); durs.append(4500)
nt = mill["qwen3_no_think"]
frame("Qwen3-1.7B, thinking off", f"answers at once: {nt['tokens']} tokens",
      textwrap.wrap(re.sub(r"\s+", " ", nt["answer"]), 88)[:7], INK,
      f"✗ {final_answer(nt['answer']).replace(chr(92) + 'text{ hours}', '')} hours", False); durs.append(4500)
th = mill["qwen3_think"]
steps = np.linspace(10, len(lines), 14).astype(int)
for k, n in enumerate(steps):
    frame("Qwen3-1.7B, thinking on: the hidden scratchpad (<think> ... </think>)",
          f"thinking... {len(' '.join(lines[:n]).split()):,} of {len(thinking.split()):,} words",
          lines[max(0, n - 14):n], INK2); durs.append(650)
frame("Qwen3-1.7B, thinking on: then the visible answer",
      f"{th['tokens']:,} tokens in total, {th['seconds']:.0f} s instead of {nt['seconds']:.1f} s",
      lines[-6:] + ["", "</think>"], INK2,
      f"✓ {final_answer(th['answer'])} hours", True); durs.append(5000)
frames[0].save(OUT / "09_thinking.gif", save_all=True, append_images=frames[1:], duration=durs, loop=0)
print("wrote 09_thinking.gif")

(OUT / "facts.json").write_text(json.dumps(FACTS, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("wrote facts.json")
