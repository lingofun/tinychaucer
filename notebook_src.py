# %% [markdown]
# # TinyChaucer: pretraining a ~13M-parameter Middle English LM from scratch
#
# A runnable version of *Path A: Pretraining "TinyChaucer" from Scratch*: data curation, a custom 8k byte-level BPE
# tokenizer, packed 512-token blocks, a Llama-style model (RoPE, RMSNorm, SwiGLU, GQA) and a Warmup-Stable-Decay
# learning-rate schedule, on a single Colab GPU (T4, L4 or A100).
#
# Code: https://github.com/lingofun/tinychaucer · Model: https://huggingface.co/zwfiles/tinychaucer-15m
#
# Changes from the guide, and why:
# - **More real Middle English.** The guide's six books are kept, but Malory (Gutenberg 1251/1252) is a modern-spelling
#   edition, and the six books come to only ~1M tokens. Skeat's Chaucer vols 1-3, Gower's *Confessio Amantis* and
#   *Piers Plowman* vol 2 are added.
# - **Line-level cleaning.** Skeat's and Gower's editions carry line numbers and textual-variant notes
#   ("Cp. Ed. which that") that a model would learn as Middle English; those lines are dropped.
# - The tokenizer is trained on the documents themselves (not on the joined file with literal `<|endoftext|>`
#   strings), and returns no `token_type_ids`, which Llama's `generate()` rejects.
# - `torch.amp` instead of the deprecated `torch.cuda.amp`; bf16 where the GPU has it (L4/A100), fp16 + GradScaler on T4.
# - Every eval is logged to `train_log.json` and plotted, so the WSD decay phase can be seen, not just printed.

# %%
!pip install -q torch transformers datasets tokenizers accelerate

# %%
import os, re, json, math, time, random, urllib.request
import torch

print("CUDA available:", torch.cuda.is_available())
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    print("Device:", torch.cuda.get_device_name(0))
# bf16 needs no loss scaling. A T4 (compute capability 7.5) has no bf16 tensor cores: torch.cuda.is_bf16_supported()
# still says True there (emulation) but runs several times slower, so it trains in fp16 with a GradScaler instead.
AMP_DTYPE = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
print("Mixed precision:", AMP_DTYPE)

SMOKE = os.environ.get("TINYCHAUCER_SMOKE") == "1"   # a 1-minute local check of every cell
random.seed(42); torch.manual_seed(42)

# %% [markdown]
# ## Step 2: Download and clean Middle English texts
# Poetry (Chaucer, *Gawain*, Gower, Langland) mixed with prose (Malory, *The Forme of Cury*, Chaucer's *Boece* and
# *Astrolabe*), so the model doesn't only speak in rhyming couplets.

# %%
os.makedirs("data/raw", exist_ok=True)

BOOKS = {
    # The guide's six
    "canterbury_tales": 22120,   # Chaucer's Works vol 4 (Skeat)
    "morte_darthur_1": 1251,     # Malory, modern spelling
    "morte_darthur_2": 1252,
    "sir_gawain": 14568,
    "forme_of_cury": 8102,
    "piers_plowman_1": 43660,
    # Added: more real Middle English
    "chaucer_vol1_romaunt_minor_poems": 43089,
    "chaucer_vol2_boece_troilus": 44833,
    "chaucer_vol3_fame_legend_astrolabe": 45027,
    "gower_confessio_amantis": 266,
    "piers_plowman_2": 43661,
}
if SMOKE:
    BOOKS = {k: BOOKS[k] for k in ("sir_gawain", "forme_of_cury")}

def strip_gutenberg_boilerplate(text: str) -> str:
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    return text[start.end() if start else 0 : end.start() if end else len(text)]

# Manuscript sigla and editorial abbreviations that mark a textual-variant note, e.g. "Cp. Ed. which that; Cm. om."
APPARATUS = re.compile(
    r"(?<![A-Za-z])(om|MSS?|Th|Cp|Cm|Cl|Hl|Hn|Ed|Ln|Pt|Gg|Ff|Tn|Bo|Sl|Ar|Harl|Corp|Petw|Lansd|Camb|Ellesm|Hengw|Addit|Fairf|Bodl|Tanner|Selden)\.\s"
)
TRAILING_LINE_NO = re.compile(r"\s{2,}\(?\d{1,5}\)?(\s+\(?\d{1,5}\)?)?\s*$")

def clean_lines(text: str) -> str:
    out = []
    for line in text.replace("\r", "").split("\n"):
        s = TRAILING_LINE_NO.sub("", line.rstrip())
        s = re.sub(r"\[\d+\]|\[[A-Z]\]", "", s).replace("_", "").strip()
        if s:
            digits = sum(c.isdigit() for c in s)
            if digits / len(s) > 0.05 or s.isdigit():
                continue  # collation notes, indexes, page refs
            if APPARATUS.search(s) or s.startswith(("[Footnote", "[Illustration", "[Transcriber")):
                continue
        out.append(s)
    cleaned = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()

corpus_docs, sources = [], []
for name, gid in BOOKS.items():
    path = f"data/raw/{name}.txt"
    url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
    try:
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        body = strip_gutenberg_boilerplate(raw)
        clean = clean_lines(body)
        corpus_docs.append(clean)
        sources.append({"name": name, "gutenberg_id": gid, "raw_chars": len(body), "clean_chars": len(clean)})
        print(f"{name:36s} {len(body):>10,} -> {len(clean):>10,} chars")
    except Exception as e:
        print(f"Skipped {name}: {e}")

with open("data/middle_english_corpus.txt", "w", encoding="utf-8") as f:
    f.write("\n\n<|endoftext|>\n\n".join(corpus_docs))

total_chars = sum(len(d) for d in corpus_docs)
print(f"\nTotal corpus: {total_chars:,} characters (~{total_chars // 5:,} words)")

# %% [markdown]
# ## Step 3: Train a custom 8,192-token byte-level BPE tokenizer
# A small vocabulary keeps the embedding matrix (vocab x 384) to ~3M of the model's parameters.

# %%
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
from transformers import PreTrainedTokenizerFast

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=8192,
    min_frequency=2,
    special_tokens=["<|endoftext|>", "<|pad|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes, so no character is ever unknown
)
tokenizer.train_from_iterator(corpus_docs, trainer)
tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

os.makedirs("tinychaucer_tokenizer", exist_ok=True)
tokenizer.save("tinychaucer_tokenizer/tokenizer.json")

hf_tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer,
    bos_token="<|endoftext|>",
    eos_token="<|endoftext|>",
    unk_token="<|endoftext|>",
    pad_token="<|pad|>",
    model_input_names=["input_ids", "attention_mask"],
)
hf_tokenizer.save_pretrained("tinychaucer_tokenizer")

for sample in [
    "Whan that Aprille with his shoures soote, the knyght rood thurgh the wode.",
    "When April with its sweet showers, the knight rode through the wood.",
    "Þe kny3t ȝede to þe castel and toke his leue.",
]:
    toks = hf_tokenizer.tokenize(sample)
    print(f"{len(sample.split()):2d} words -> {len(toks):2d} tokens | {toks}")

# %% [markdown]
# ## Step 4: Pack the dataset into fixed 512-token blocks
# Documents are joined with `<|endoftext|>` into one stream and sliced, so no compute is spent on padding.

# %%
from torch.utils.data import Dataset

BLOCK_SIZE = 512
eos_id = hf_tokenizer.eos_token_id

all_ids = []
for doc in corpus_docs:
    all_ids.extend(hf_tokenizer.encode(doc) + [eos_id])

num_blocks = len(all_ids) // BLOCK_SIZE
blocks = [all_ids[i * BLOCK_SIZE : (i + 1) * BLOCK_SIZE] for i in range(num_blocks)]
random.seed(42)
random.shuffle(blocks)

split_idx = int(0.95 * len(blocks))
train_blocks, val_blocks = blocks[:split_idx], blocks[split_idx:]
print(f"Total tokens: {len(all_ids):,} ({total_chars / len(all_ids):.2f} chars/token)")
print(f"Train blocks: {len(train_blocks):,} | Val blocks: {len(val_blocks):,}")

class PackedDataset(Dataset):
    def __init__(self, blocks):
        self.blocks = blocks
    def __len__(self):
        return len(self.blocks)
    def __getitem__(self, idx):
        x = torch.tensor(self.blocks[idx], dtype=torch.long)
        return {"input_ids": x, "labels": x.clone()}

train_ds, val_ds = PackedDataset(train_blocks), PackedDataset(val_blocks)

# %% [markdown]
# ## Step 5: A ~13M-parameter Llama-style model (RoPE, RMSNorm, SwiGLU, GQA), randomly initialised

# %%
from transformers import LlamaConfig, LlamaForCausalLM

config = LlamaConfig(
    vocab_size=len(hf_tokenizer),
    hidden_size=384,
    intermediate_size=1024,
    num_hidden_layers=6,
    num_attention_heads=6,
    num_key_value_heads=2,          # Grouped-Query Attention
    max_position_embeddings=BLOCK_SIZE,
    rms_norm_eps=1e-5,
    tie_word_embeddings=True,       # input and output embeddings share weights
    bos_token_id=eos_id,
    eos_token_id=eos_id,
    pad_token_id=hf_tokenizer.pad_token_id,
)
model = LlamaForCausalLM(config).to(DEVICE)
param_count = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {param_count / 1e6:.2f}M "
      f"(embeddings {model.model.embed_tokens.weight.numel() / 1e6:.2f}M, tied with the output head)")

# %% [markdown]
# ## Step 6: Pretrain with a Warmup-Stable-Decay (WSD) schedule
# - **Warmup (10%)**: LR ramps linearly from 0 to `MAX_LR`.
# - **Stable (75%)**: LR held at `MAX_LR`.
# - **Decay (15%)**: LR falls linearly to 5% of peak; validation loss should drop noticeably here.

# %%
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

BATCH_SIZE = 16
EPOCHS = int(os.environ.get("TINYCHAUCER_EPOCHS", 5))
MAX_LR = 1e-3
EVAL_EVERY = 50

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

total_steps = len(train_loader) * EPOCHS
if SMOKE:
    total_steps, EVAL_EVERY = 20, 10
warmup_steps = int(0.10 * total_steps)
stable_steps = int(0.75 * total_steps)
decay_steps = total_steps - warmup_steps - stable_steps

def wsd_lr_lambda(step: int) -> float:
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    if step < warmup_steps + stable_steps:
        return 1.0
    progress = (step - warmup_steps - stable_steps) / max(1, decay_steps)
    return max(0.05, 1.0 - progress)

optimizer = AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.1, betas=(0.9, 0.95))
scheduler = LambdaLR(optimizer, wsd_lr_lambda)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda" and AMP_DTYPE == torch.float16))

def autocast():
    return torch.autocast(device_type=DEVICE, dtype=AMP_DTYPE, enabled=(DEVICE == "cuda"))

@torch.no_grad()
def evaluate():
    model.eval()
    total, n = 0.0, 0
    for batch in val_loader:
        with autocast():
            out = model(input_ids=batch["input_ids"].to(DEVICE), labels=batch["labels"].to(DEVICE))
        total += out.loss.item(); n += 1
    model.train()
    avg = total / max(1, n)
    return avg, math.exp(min(avg, 20))

def phase(step):
    return "warmup" if step <= warmup_steps else "stable" if step <= warmup_steps + stable_steps else "decay"

print(f"{total_steps} steps = {EPOCHS} epochs x {len(train_loader)} batches of {BATCH_SIZE}x{BLOCK_SIZE} tokens "
      f"(warmup {warmup_steps}, stable {stable_steps}, decay {decay_steps})")

log, lr_trace, recent = [], [], []
global_step, t0 = 0, time.time()
model.train()
done = False
for epoch in range(EPOCHS):
    for batch in train_loader:
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            loss = model(input_ids=batch["input_ids"].to(DEVICE), labels=batch["labels"].to(DEVICE)).loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        lr_trace.append(scheduler.get_last_lr()[0])  # the LR this step used
        scheduler.step()
        global_step += 1
        recent.append(loss.item())

        if global_step % EVAL_EVERY == 0 or global_step == total_steps:
            val_loss, val_ppl = evaluate()
            lr = lr_trace[-1]
            train_loss, recent = sum(recent) / len(recent), []  # mean over the interval, not one noisy batch
            log.append({"step": global_step, "epoch": epoch + 1, "phase": phase(global_step), "train_loss": train_loss,
                        "val_loss": val_loss, "val_ppl": val_ppl, "grad_norm": float(grad_norm), "lr": lr,
                        "elapsed_s": round(time.time() - t0, 1)})
            print(f"Step {global_step:4d}/{total_steps} [{phase(global_step):6s}] | Train Loss: {train_loss:.3f} | "
                  f"Val Loss: {val_loss:.3f} (PPL: {val_ppl:.1f}) | GradNorm: {grad_norm:.2f} | LR: {lr:.2e} | "
                  f"{time.time() - t0:.0f}s", flush=True)
        if global_step >= total_steps:
            done = True
            break
    if done:
        break

os.makedirs("tinychaucer-15m", exist_ok=True)
model.save_pretrained("tinychaucer-15m")
hf_tokenizer.save_pretrained("tinychaucer-15m")
meta = {"params": param_count, "tokens": len(all_ids), "train_blocks": len(train_blocks), "val_blocks": len(val_blocks),
        "block_size": BLOCK_SIZE, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "total_steps": total_steps,
        "warmup_steps": warmup_steps, "stable_steps": stable_steps, "decay_steps": decay_steps, "max_lr": MAX_LR,
        "amp_dtype": str(AMP_DTYPE), "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
        "train_seconds": round(time.time() - t0, 1), "sources": sources, "log": log, "lr_trace": lr_trace}
with open("tinychaucer-15m/train_log.json", "w") as f:
    json.dump(meta, f, indent=1)
print("Saved pretrained checkpoint to ./tinychaucer-15m")

# %% [markdown]
# ### The loss curves
# Two panels on one step axis (loss and LR have different scales, so they don't share a y-axis). The shaded band is
# the decay phase.

# %%
import matplotlib
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
steps = [r["step"] for r in log]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
for ax in (ax1, ax2):
    ax.axvspan(warmup_steps + stable_steps, total_steps, color="#f2f2f2", zorder=0, lw=0)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
ax1.plot(steps, [r["train_loss"] for r in log], color=BLUE, lw=2, marker="o", ms=3, label="Train loss (mean since last eval)")
ax1.plot(steps, [r["val_loss"] for r in log], color=ORANGE, lw=2, marker="o", ms=3, label="Validation loss")
for key, color in (("train_loss", BLUE), ("val_loss", ORANGE)):
    ax1.annotate(f"{log[-1][key]:.2f}", (steps[-1], log[-1][key]), xytext=(6, 0), textcoords="offset points",
                 va="center", fontsize=9, color=INK)
ax1.set_ylabel("Cross-entropy loss", color=INK2)
ax1.set_title(f"TinyChaucer pretraining ({param_count / 1e6:.1f}M params, {len(all_ids) / 1e6:.2f}M tokens, "
              f"{EPOCHS} epochs)", loc="left", color=INK, fontsize=11)
ax1.legend(frameon=False, fontsize=9, labelcolor=INK)
ax1.text(warmup_steps + stable_steps, ax1.get_ylim()[1], " decay", va="top", fontsize=9, color=INK2)
ax2.plot(range(1, len(lr_trace) + 1), lr_trace, color=BLUE, lw=2)
ax2.set_ylabel("Learning rate", color=INK2); ax2.set_xlabel("Step", color=INK2)
ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
fig.tight_layout()
fig.savefig("tinychaucer-15m/loss_curve.png", dpi=150)
plt.show()

# %% [markdown]
# ## Step 7: Generate Middle English completions at different temperatures

# %%
model.eval()
PROMPTS = [
    "And whan the knyght cam unto the castel,",
    "Whan that Aprille with his shoures soote",
    "Take pork and seeþ it wel, and",
]
samples = []
for prompt in PROMPTS:
    inputs = hf_tokenizer(prompt, return_tensors="pt").to(DEVICE)
    for temperature in (0.5, 0.8, 1.1):
        torch.manual_seed(0)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120, do_sample=True, temperature=temperature, top_p=0.92,
                                 repetition_penalty=1.15, pad_token_id=hf_tokenizer.pad_token_id)
        text = hf_tokenizer.decode(out[0], skip_special_tokens=True)
        samples.append({"prompt": prompt, "temperature": temperature, "text": text})
        print(f"--- T={temperature} ---\n{text}\n")
with open("tinychaucer-15m/samples.json", "w", encoding="utf-8") as f:
    json.dump(samples, f, ensure_ascii=False, indent=1)

# %% [markdown]
# ## What to look for
# - **The WSD decay phase:** validation loss drops noticeably in the shaded final 15% of steps.
# - **Overfitting:** on a ~2M-token corpus the train loss keeps falling while the validation loss flattens or rises
#   in later epochs: the data ceiling that motivates bigger corpora or continued pretraining (Path B).

# %%
import shutil
shutil.make_archive("tinychaucer-15m", "zip", "tinychaucer-15m")
print("Wrote tinychaucer-15m.zip")
