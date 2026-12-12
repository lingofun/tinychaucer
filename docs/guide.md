# Path A: Pretraining "TinyChaucer" from Scratch (Google Colab Guide)

This guide walks you through the core pretraining lifecycle of a Large Language Model by building a **~15M-parameter Middle English language model** from zero on a single Google Colab GPU (T4, L4, or A100).

## What You Will Experience
1. **Data Curation & Cleaning:** Downloading public-domain Middle English prose and poetry from Project Gutenberg and stripping modern boilerplate.
2. **Custom BPE Tokenization:** Training an 8,192-token Byte-Level BPE tokenizer from scratch and observing how it handles unstandardized medieval spelling (*knyght* vs. *knight*, `þ`, `ȝ`).
3. **Data Packing:** Concatenating documents into fixed-length blocks separated by `<|endoftext|>` so the GPU never wastes compute on padding.
4. **Pretraining with a WSD Schedule:** Training a modern Llama-style architecture (RoPE, RMSNorm, SwiGLU, GQA) using a **Warmup-Stable-Decay (WSD)** learning rate schedule—the same schedule used by OpenEuroLLM.
5. **Sampling & Evaluation:** Measuring validation perplexity and generating Middle English completions at different temperatures.

---

## Step 1: Colab Environment Setup

Open a new Google Colab notebook, go to **Runtime → Change runtime type**, and select **T4 GPU** (or L4/A100 if available). Run the following cell:

```bash
!pip install -q torch transformers datasets tokenizers accelerate
```

Verify your GPU:

```python
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
```

---

## Step 2: Download & Clean Middle English Texts

To avoid a model that only speaks in rhyming couplets, we mix **poetry** (Chaucer, *Sir Gawain*) with **prose** (Malory's *Le Morte d'Arthur*, *The Forme of Cury* medieval cookbook, and chronicles).

```python
import os
import re
import urllib.request

os.makedirs("data/raw", exist_ok=True)

# Public-domain Middle English texts on Project Gutenberg
BOOKS = {
    "canterbury_tales": "https://www.gutenberg.org/cache/epub/22120/pg22120.txt",
    "morte_darthur_1": "https://www.gutenberg.org/cache/epub/1251/pg1251.txt",
    "morte_darthur_2": "https://www.gutenberg.org/cache/epub/1252/pg1252.txt",
    "sir_gawain": "https://www.gutenberg.org/cache/epub/14568/pg14568.txt",
    "forme_of_cury": "https://www.gutenberg.org/cache/epub/8102/pg8102.txt",
    "piers_plowman": "https://www.gutenberg.org/cache/epub/43660/pg43660.txt",
}

def strip_gutenberg_boilerplate(text: str) -> str:
    start_match = re.search(r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    end_match = re.search(r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    start_idx = start_match.end() if start_match else 0
    end_idx = end_match.start() if end_match else len(text)
    cleaned = text[start_idx:end_idx].strip()
    # Normalize excessive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned

corpus_docs = []
for name, url in BOOKS.items():
    path = f"data/raw/{name}.txt"
    try:
        urllib.request.urlretrieve(url, path)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        clean = strip_gutenberg_boilerplate(raw)
        corpus_docs.append(clean)
        print(f"Downloaded {name}: {len(clean):,} characters")
    except Exception as e:
        print(f"Skipped {name}: {e}")

# Save combined corpus for tokenizer training
with open("data/middle_english_corpus.txt", "w", encoding="utf-8") as f:
    f.write("\n\n<|endoftext|>\n\n".join(corpus_docs))

total_chars = sum(len(d) for d in corpus_docs)
print(f"\nTotal corpus size: {total_chars:,} characters (~{total_chars // 5:,} words)")
```

> **Tip:** To scale up to 15M–50M words, you can also download plain-text archives from the University of Michigan's **Corpus of Middle English Prose and Verse (CMEPV)** and drop them into `data/raw/`.

---

## Step 3: Train a Custom 8k BPE Tokenizer

Keeping the vocabulary small (**8,192 tokens**) ensures the embedding matrix doesn't consume half of our ~15M parameters.

```python
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
from transformers import PreTrainedTokenizerFast

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=8192,
    min_frequency=2,
    special_tokens=["<|endoftext|>", "<|pad|>"],
)

tokenizer.train(["data/middle_english_corpus.txt"], trainer)
tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

os.makedirs("tinychaucer_tokenizer", exist_ok=True)
tokenizer.save("tinychaucer_tokenizer/tokenizer.json")

hf_tokenizer = PreTrainedTokenizerFast(
    tokenizer_file="tinychaucer_tokenizer/tokenizer.json",
    bos_token="<|endoftext|>",
    eos_token="<|endoftext|>",
    pad_token="<|pad|>",
)
hf_tokenizer.save_pretrained("tinychaucer_tokenizer")

# Inspect how it tokenizes Middle English spelling variations
sample = "Whan that Aprille with his shoures soote, the knyght rood thurgh the wode."
tokens = hf_tokenizer.tokenize(sample)
print("Tokens:", tokens)
print(f"Word count: {len(sample.split())} | Token count: {len(tokens)}")
```

---

## Step 4: Pack the Dataset into Fixed Context Blocks

Instead of padding short lines, we tokenize every document, append `<|endoftext|>`, concatenate them into one long stream, and slice them into `block_size = 512` chunks.

```python
import random
from torch.utils.data import Dataset

BLOCK_SIZE = 512
eos_id = hf_tokenizer.eos_token_id

all_ids = []
for doc in corpus_docs:
    ids = hf_tokenizer.encode(doc)
    all_ids.extend(ids + [eos_id])

# Slice into fixed-length blocks
num_blocks = len(all_ids) // BLOCK_SIZE
blocks = [all_ids[i * BLOCK_SIZE : (i + 1) * BLOCK_SIZE] for i in range(num_blocks)]

random.seed(42)
random.shuffle(blocks)

split_idx = int(0.95 * len(blocks))
train_blocks = blocks[:split_idx]
val_blocks = blocks[split_idx:]

print(f"Total tokens: {len(all_ids):,}")
print(f"Train blocks: {len(train_blocks):,} | Val blocks: {len(val_blocks):,}")

class PackedDataset(Dataset):
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        x = torch.tensor(self.blocks[idx], dtype=torch.long)
        return {"input_ids": x, "labels": x.clone()}

train_ds = PackedDataset(train_blocks)
val_ds = PackedDataset(val_blocks)
```

---

## Step 5: Define a ~15M Parameter Llama-Style Model

We use Hugging Face's `LlamaConfig` to instantiate a modern decoder-only transformer (RoPE, RMSNorm, SwiGLU, Grouped-Query Attention) with random weights.

```python
from transformers import LlamaConfig, LlamaForCausalLM

config = LlamaConfig(
    vocab_size=len(hf_tokenizer),
    hidden_size=384,
    intermediate_size=1024,
    num_hidden_layers=6,
    num_attention_heads=6,
    num_key_value_heads=2,   # Grouped-Query Attention (GQA)
    max_position_embeddings=BLOCK_SIZE,
    rms_norm_eps=1e-5,
    tie_word_embeddings=True, # Tie embeddings to save parameters at small scale
    bos_token_id=eos_id,
    eos_token_id=eos_id,
    pad_token_id=hf_tokenizer.pad_token_id,
)

model = LlamaForCausalLM(config).to("cuda")
param_count = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {param_count / 1e6:.2f}M")
```

---

## Step 6: Pretrain with a Warmup-Stable-Decay (WSD) Schedule

In a **WSD** schedule:
* **Warmup (10%):** Linearly ramp learning rate from `0` to `max_lr`.
* **Stable (75%):** Hold `max_lr` constant while the model absorbs broad language structure.
* **Decay / Annealing (15%):** Rapidly decay the learning rate toward `0` to sharpen predictions and drop validation loss.

```python
import math
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

BATCH_SIZE = 16
EPOCHS = 5
MAX_LR = 1e-3

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

total_steps = len(train_loader) * EPOCHS
warmup_steps = int(0.10 * total_steps)
stable_steps = int(0.75 * total_steps)
decay_steps = total_steps - warmup_steps - stable_steps

def wsd_lr_lambda(current_step: int) -> float:
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    elif current_step < warmup_steps + stable_steps:
        return 1.0
    else:
        progress = float(current_step - warmup_steps - stable_steps) / float(max(1, decay_steps))
        return max(0.05, 1.0 - progress)  # Linear decay to 5% of peak LR

optimizer = AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.1, betas=(0.9, 0.95))
scheduler = LambdaLR(optimizer, wsd_lr_lambda)
scaler = torch.cuda.amp.GradScaler(enabled=True)

def evaluate():
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to("cuda")
            labels = batch["labels"].to("cuda")
            with torch.cuda.amp.autocast(dtype=torch.float16):
                out = model(input_ids=input_ids, labels=labels)
            total_loss += out.loss.item()
    model.train()
    avg_loss = total_loss / max(1, len(val_loader))
    return avg_loss, math.exp(min(avg_loss, 20))

global_step = 0
model.train()

for epoch in range(EPOCHS):
    for batch in train_loader:
        input_ids = batch["input_ids"].to("cuda")
        labels = batch["labels"].to("cuda")

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(dtype=torch.float16):
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        global_step += 1
        if global_step % 50 == 0 or global_step == total_steps:
            val_loss, val_ppl = evaluate()
            lr = scheduler.get_last_lr()[0]
            print(
                f"Step {global_step:4d}/{total_steps} | "
                f"Train Loss: {loss.item():.3f} | "
                f"Val Loss: {val_loss:.3f} (PPL: {val_ppl:.1f}) | "
                f"GradNorm: {grad_norm:.2f} | LR: {lr:.2e}"
            )

model.save_pretrained("tinychaucer-15m")
hf_tokenizer.save_pretrained("tinychaucer-15m")
print("Saved pretrained checkpoint to ./tinychaucer-15m")
```

---

## Step 7: Generate Middle English Completions

```python
model.eval()
prompt = "And whan the knyght cam unto the castel,"
inputs = hf_tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.8,
        top_p=0.92,
        repetition_penalty=1.15,
        pad_token_id=hf_tokenizer.pad_token_id,
    )

print(hf_tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

## Key Takeaways to Observe
* **Watch the WSD Decay Phase:** Notice how validation loss drops noticeably during the final 15% of steps when the learning rate decays.
* **Watch for Overfitting:** On a ~1M–3M token corpus, `Train Loss` will keep dropping while `Val Loss` plateaus or starts rising after a few epochs. This is the exact data-ceiling problem that motivates larger corpora or Continued Pretraining (Path B).