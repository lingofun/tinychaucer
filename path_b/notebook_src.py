# %% [markdown]
# # TinyChaucer Assistant: Qwen2.5-1.5B -> CPT -> SFT -> DPO -> GGUF
#
# A runnable version of *Path B: Building a Middle English Assistant*. A 1.5B open base model is adapted with QLoRA in
# three stages on one Colab GPU: continued pretraining on Middle English prose, supervised fine-tuning on Middle
# English questions and answers, and DPO to prefer Middle English over modern or anachronistic answers. Every stage is
# measured on the same held-out questions, so you can see what each one adds.
#
# Model: https://huggingface.co/zwfiles/tinychaucer-assistant-1.5b ·
# Data: https://huggingface.co/datasets/zwfiles/middle-english-qa-synthetic
#
# Changes from the guide, and why:
# - **CPT on the cleaned Path A corpus** (11 Gutenberg volumes: Chaucer, Gower, Langland, *Gawain*, Malory,
#   *The Forme of Cury*), not raw Malory vol 1 + *Forme of Cury*. Malory is in modern spelling, and the editions'
#   variant notes would be learnt as Middle English. 3% of passages are held out to measure perplexity.
# - **Real SFT and DPO data.** The guide trains on 3 examples x 20 and 2 pairs x 15, and says to use 1,000-5,000
#   synthetic ones. Here: about 2,000 items written by Gemini (through Colab's `google.colab.ai`), kept only when their
#   Middle English is made of words found in the corpus and has no modern words (`path_b/gen_data.py`,
#   `path_b/filter_data.py`). Half the questions are in modern English, half in Middle English.
# - **Loss on the answer only.** The guide says "assistant-only loss masking" but its SFT trains on the whole
#   conversation. Prompt-completion data makes TRL mask the prompt.
# - **The assistant turn ends at `<|im_end|>`**, the token the chat template closes turns with, so generation (and
#   Ollama) stops after the answer.
# - **DPO reference = the SFT model.** With a PEFT model and `ref_model=None`, TRL 1.x copies the trained adapter as the
#   reference (older TRL silently used the base model by disabling the adapter).
# - **`<|im_end|>` starts from the embedding of `<|endoftext|>`.** Qwen's base model barely knows `<|im_end|>` and LoRA
#   can't train embeddings, so without this the assistant never stops talking (it didn't, in our first run).
# - **Gentler DPO** (lr 2e-5 plus an SFT term on the chosen answers): the guide's lr 5e-5 over-optimised (Step 5).
# - **Evaluation after every stage**: held-out perplexity, the share of answer words that are Middle English, the rate
#   of modern words, and whether the model prefers the Middle English answer to a modern one.
# - bf16 on L4/A100, fp16 on T4.

# %%
!pip install -q -U transformers datasets accelerate peft bitsandbytes trl

# %%
import os, re, json, math, time, random, urllib.request, collections
import torch

SMOKE = os.environ.get("PATHB_SMOKE") == "1"          # a few steps of everything, to check the notebook
MERGE_AND_GGUF = os.environ.get("PATHB_MERGE", "1") == "1"  # Step 7 (merge + GGUF) is slow; skip it with PATHB_MERGE=0
DATA_REPO = "zwfiles/middle-english-qa-synthetic"
MODEL_ID = "Qwen/Qwen2.5-1.5B"
SYSTEM = "Thou art a wise clerk of fourteenth-century Engelond. Answere alle questiouns in trewe Middel Englissh prose."

assert torch.cuda.is_available(), "Pick a GPU runtime (Runtime -> Change runtime type)."
print("Device:", torch.cuda.get_device_name(0))
BF16 = torch.cuda.get_device_capability()[0] >= 8      # a T4 (7.5) only emulates bf16, slowly
DTYPE = torch.bfloat16 if BF16 else torch.float16
print("Compute dtype:", DTYPE)
random.seed(42); torch.manual_seed(42)
os.makedirs("results", exist_ok=True)

# %% [markdown]
# ## Step 2: Load the 1.5B base model in 4-bit with LoRA adapters (QLoRA)

# %%
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPE,
                                bnb_4bit_use_double_quant=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
IM_END = tokenizer.convert_tokens_to_ids("<|im_end|>")
STOP_IDS = [IM_END, tokenizer.convert_tokens_to_ids("<|endoftext|>")]

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto", dtype=DTYPE)

# The base model has barely seen <|im_end|>, the token that ends a chat turn: its embedding has under half the average
# norm, and after a whole answer the model gives it p = 0.0003. Embeddings are tied to the output head and LoRA trains
# neither, so in our first run the assistant never stopped and every answer ran to the token limit. Giving <|im_end|>
# the embedding of <|endoftext|> (which the model knows well as "the text ends here") fixes that: LoRA only has to learn
# *when* to end. (PEFT's trainable_token_indices would train the row instead, but TRL 1.20's fused LM-head loss reads
# lm_head.weight directly and fails on PEFT's wrapper.) The same copy is made before merging (Step 7).
def init_im_end(m):
    emb = m.get_input_embeddings().weight
    eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    with torch.no_grad():
        emb[IM_END] = emb[eot]
        if m.get_output_embeddings().weight.data_ptr() != emb.data_ptr():  # untied head: set its row too
            m.get_output_embeddings().weight[IM_END] = m.get_output_embeddings().weight[eot]
init_im_end(model)
model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# %% [markdown]
# ## Data: the Middle English corpus (CPT) and the synthetic Q&A (SFT, DPO, evaluation)

# %%
BOOKS = {
    "canterbury_tales": 22120, "morte_darthur_1": 1251, "morte_darthur_2": 1252, "sir_gawain": 14568,
    "forme_of_cury": 8102, "piers_plowman_1": 43660, "chaucer_vol1_romaunt_minor_poems": 43089,
    "chaucer_vol2_boece_troilus": 44833, "chaucer_vol3_fame_legend_astrolabe": 45027,
    "gower_confessio_amantis": 266, "piers_plowman_2": 43661,
}

def strip_gutenberg_boilerplate(text):
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    return text[start.end() if start else 0 : end.start() if end else len(text)]

APPARATUS = re.compile(
    r"(?<![A-Za-z])(om|MSS?|Th|Cp|Cm|Cl|Hl|Hn|Ed|Ln|Pt|Gg|Ff|Tn|Bo|Sl|Ar|Harl|Corp|Petw|Lansd|Camb|Ellesm|Hengw|Addit|Fairf|Bodl|Tanner|Selden)\.\s")
TRAILING_LINE_NO = re.compile(r"\s{2,}\(?\d{1,5}\)?(\s+\(?\d{1,5}\)?)?\s*$")

def clean_lines(text):
    out = []
    for line in text.replace("\r", "").split("\n"):
        s = TRAILING_LINE_NO.sub("", line.rstrip())
        s = re.sub(r"\[\d+\]|\[[A-Z]\]", "", s).replace("_", "").strip()
        if s:
            if sum(c.isdigit() for c in s) / len(s) > 0.05 or s.isdigit():
                continue
            if APPARATUS.search(s) or s.startswith(("[Footnote", "[Illustration", "[Transcriber")):
                continue
        out.append(s)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()

os.makedirs("data/raw", exist_ok=True)
passages = []
for name, gid in BOOKS.items():
    path = f"data/raw/{name}.txt"
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt", path)
    text = clean_lines(strip_gutenberg_boilerplate(open(path, encoding="utf-8", errors="ignore").read()))
    # ~1,500-character passages, cut at blank lines so verse and recipes stay whole
    buf = ""
    for para in text.split("\n\n"):
        if len(buf) + len(para) > 1500 and len(buf) > 300:
            passages.append({"text": buf.strip(), "book": name}); buf = ""
        buf += para + "\n\n"
    if len(buf) > 300:
        passages.append({"text": buf.strip(), "book": name})
random.shuffle(passages)
n_held = max(50, int(0.03 * len(passages)))
cpt_heldout, cpt_train = passages[:n_held], passages[n_held:]
if SMOKE:
    cpt_train, cpt_heldout = cpt_train[:64], cpt_heldout[:16]
print(f"CPT passages: {len(cpt_train):,} train, {len(cpt_heldout):,} held out")

# The synthetic Q&A: local files if present (as uploaded by scripts/colab_run.sh), else the Hugging Face dataset
def load_jsonl(name):
    local = f"data/qa/{name}"
    if not os.path.exists(local):
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(DATA_REPO, name, repo_type="dataset")
    return [json.loads(l) for l in open(local, encoding="utf-8")]

sft_rows, dpo_rows, eval_rows = load_jsonl("sft_train.jsonl"), load_jsonl("dpo_train.jsonl"), load_jsonl("eval.jsonl")
vocab = json.load(open("data/qa/vocab.json", encoding="utf-8")) if os.path.exists("data/qa/vocab.json") else \
    json.load(open(__import__("huggingface_hub").hf_hub_download(DATA_REPO, "vocab.json", repo_type="dataset"), encoding="utf-8"))
ME_VOCAB, MODERN = set(vocab["me_vocab"]), set(vocab["modern"])
# Middle English markers: corpus words that the modern-English answers never use (whan, nat, swich, eek, thou, ...)
MARKERS = ME_VOCAB - set(vocab.get("modern_vocab", []))
if SMOKE:
    sft_rows, dpo_rows, eval_rows = sft_rows[:32], dpo_rows[:16], eval_rows[:8]
print(f"SFT {len(sft_rows):,} | DPO {len(dpo_rows):,} | eval questions {len(eval_rows):,}")
print("Example:", json.dumps(sft_rows[0], ensure_ascii=False)[:600])

# %% [markdown]
# ## How each stage is measured
# - **Held-out perplexity** on Middle English passages the model never trained on (CPT's own target).
# - **Middle English markers**: the share of answer words that are distinctively Middle English, i.e. in the corpus
#   but never used by the modern-English answers (*whan, nat, swich, eek, thou*). The reference answers score about
#   the value printed below; plain modern English scores near 0. (The share of words found in the corpus at all is
#   also kept, but it is high even for modern English, since Malory and the editors' introductions are in the corpus.)
# - **Modern-word rate**: answers containing any word from a list of modern things (phone, vitamin, kilogram, ...).
# - **Stopped**: answers that end with `<|im_end|>` instead of running into the 160-token limit.
# - **Prefers Middle English**: on held-out pairs, the share where the model gives the Middle English answer a higher
#   mean log-probability per token than the modern or anachronistic one.

# %%
WORD = re.compile(r"[a-zþȝæð]+(?:-[a-zþȝæð]+)*", re.I)

def chat_prompt(question):
    return tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
                                         tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def heldout_ppl(rows, max_len=512):
    model.eval()
    nll, n = 0.0, 0
    for r in rows:
        ids = tokenizer(r["text"], return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(model.device)
        out = model(input_ids=ids, labels=ids)
        nll += out.loss.item() * (ids.shape[1] - 1); n += ids.shape[1] - 1
    return math.exp(nll / n)

@torch.no_grad()
def answer_all(questions, batch=16, max_new_tokens=160):
    model.eval()
    tokenizer.padding_side = "left"
    answers = []
    for i in range(0, len(questions), batch):
        enc = tokenizer([chat_prompt(q) for q in questions[i : i + batch]], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1,
                             eos_token_id=STOP_IDS, pad_token_id=tokenizer.pad_token_id)
        for o in out:
            gen = o[enc.input_ids.shape[1]:].tolist()
            STOPPED.append(any(t in STOP_IDS for t in gen))
            answers.append(tokenizer.decode(gen, skip_special_tokens=True).strip())
    tokenizer.padding_side = "right"
    return answers

STOPPED = []  # did each generated answer end with <|im_end|> (rather than run into max_new_tokens)?

@torch.no_grad()
def mean_logp(prompt_text, answer_text):
    p = tokenizer(prompt_text, add_special_tokens=False).input_ids
    a = tokenizer(answer_text + "<|im_end|>", add_special_tokens=False).input_ids
    ids = torch.tensor([p + a], device=model.device)
    logits = model(input_ids=ids).logits[0, len(p) - 1 : -1].float()
    return torch.log_softmax(logits, -1).gather(1, torch.tensor(a, device=model.device)[:, None]).mean().item()

def prefers_me(rows):
    wins = {"modern": [], "anachronistic": []}
    for r in rows:
        p = chat_prompt(r["question"])
        me = mean_logp(p, r["reference"])
        for kind in wins:
            wins[kind].append(me > mean_logp(p, r[f"answer_{kind}"]))
    return {k: sum(v) / len(v) for k, v in wins.items()}

def score_answers(answers):
    shares, markers, modern, lengths = [], [], 0, []
    for a in answers:
        ws = [w.lower() for w in WORD.findall(a)]
        shares.append(sum(w in ME_VOCAB for w in ws) / max(1, len(ws)))
        markers.append(sum(w in MARKERS for w in ws) / max(1, len(ws)))
        modern += any(w in MODERN for w in ws)
        lengths.append(len(ws))
    return {"me_markers": sum(markers) / len(markers), "me_share": sum(shares) / len(shares),
            "modern_rate": modern / len(answers),
            "mean_words": sum(lengths) / len(lengths)}

RESULTS, SAMPLES = {}, {}
QUESTIONS = [r["question"] for r in eval_rows]

def evaluate_stage(stage):
    t0 = time.time()
    STOPPED.clear()
    answers = answer_all(QUESTIONS)
    res = {"heldout_ppl": heldout_ppl(cpt_heldout), **score_answers(answers), "stopped": sum(STOPPED) / len(STOPPED),
           **{f"prefers_me_over_{k}": v for k, v in prefers_me(eval_rows).items()}}
    RESULTS[stage], SAMPLES[stage] = res, answers
    print(f"[{stage}] " + " | ".join(f"{k} {v:.3f}" for k, v in res.items()) + f" ({time.time() - t0:.0f}s)")
    for q, a in list(zip(QUESTIONS, answers))[:2]:
        print(f"  Q: {q}\n  A: {a[:400]}\n")
    json.dump({"results": RESULTS, "reference": REFERENCE, "samples": SAMPLES, "questions": QUESTIONS}, open("results/eval.json", "w"),
              ensure_ascii=False, indent=1)

REFERENCE = score_answers([r["reference"] for r in eval_rows])
print("Reference answers:", {k: round(v, 3) for k, v in REFERENCE.items()})
evaluate_stage("base")

# %% [markdown]
# ## Step 3: Stage 1, continued pretraining (CPT) on Middle English
# A low learning rate (1e-4) teaches vocabulary, spelling and syntax without wiping out what the model already knows.

# %%
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

def train_args(cls, out, **kw):
    common = dict(output_dir=out, bf16=BF16, fp16=not BF16, save_strategy="no", report_to="none", logging_steps=10,
                  gradient_checkpointing=True)
    if SMOKE:
        common.update(max_steps=3, logging_steps=1)
    return cls(**{**common, **kw})

cpt_trainer = SFTTrainer(
    model=model,
    train_dataset=Dataset.from_list([{"text": p["text"]} for p in cpt_train]),
    processing_class=tokenizer,
    args=train_args(SFTConfig, "checkpoints/cpt", max_length=512, packing=True, per_device_train_batch_size=8,
                    gradient_accumulation_steps=2, learning_rate=1e-4, num_train_epochs=1, lr_scheduler_type="cosine",
                    warmup_steps=0.03),
)
t0 = time.time(); cpt_trainer.train(); print(f"CPT took {time.time() - t0:.0f}s")
model.save_pretrained("checkpoints/cpt_adapter")
evaluate_stage("cpt")

# %% [markdown]
# ## Step 4: Stage 2, supervised fine-tuning (SFT) on Middle English Q&A
# Prompt-completion data: the system prompt and question are the prompt, the Middle English answer the completion, and
# only the completion is trained on. Turns end with `<|im_end|>`.

# %%
tokenizer.eos_token = "<|im_end|>"        # the token that closes a chat turn; TRL appends it to each completion
model.generation_config.eos_token_id = STOP_IDS
sft_trainer = SFTTrainer(
    model=model,
    train_dataset=Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in sft_rows]),
    processing_class=tokenizer,
    args=train_args(SFTConfig, "checkpoints/sft", max_length=512, per_device_train_batch_size=8,
                    gradient_accumulation_steps=2, learning_rate=2e-4, num_train_epochs=2, lr_scheduler_type="cosine",
                    warmup_steps=0.03, completion_only_loss=True),
)
# What the loss sees for one example: only the tokens whose label isn't -100 (it should be the answer + <|im_end|>)
try:
    batch = sft_trainer.data_collator([sft_trainer.train_dataset[0]])
    print("Trained-on part of example 0:", repr(tokenizer.decode(batch["input_ids"][0][batch["labels"][0] != -100])))
except Exception as e:  # a check only; never let it stop training
    print("mask check skipped:", e)
t0 = time.time(); sft_trainer.train(); print(f"SFT took {time.time() - t0:.0f}s")
model.save_pretrained("checkpoints/sft_adapter")
evaluate_stage("sft")

# %% [markdown]
# ## Step 5: Stage 3, Direct Preference Optimization (DPO)
# `chosen` is the Middle English answer; `rejected` is a modern-English answer or a mock-archaic one full of
# anachronisms. The reference model is the SFT model (TRL copies the trained adapter as the reference).
#
# Settings differ from the guide's (lr 5e-5, plain DPO loss), which over-optimised in our first run: Middle English vs
# modern English is so easy to tell apart that the reward margin reached 14.8, even the chosen answers became less
# likely, and held-out perplexity went from 48 (SFT) to 114 with visibly less coherent answers. Of the two retries,
# lr 5e-6 changed little (marker share 0.36 -> 0.37), while lr 2e-5 with an added SFT term on the chosen answers (RPO:
# `loss_type=["sigmoid", "sft"]`) reached the reference answers' Middle English marker share (0.40) at a small
# perplexity cost (48 -> 53). That is the setting used here.

# %%
from trl import DPOTrainer, DPOConfig

def pair_rows(rows):
    return Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])

dpo_eval = [{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
             "chosen": [{"role": "assistant", "content": r["reference"]}],
             "rejected": [{"role": "assistant", "content": r["answer_modern"] if i % 2 else r["answer_anachronistic"]}]}
            for i, r in enumerate(eval_rows)]
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=train_args(DPOConfig, "checkpoints/dpo", beta=0.1, learning_rate=2e-5, loss_type=["sigmoid", "sft"],
                    loss_weights=[1.0, 1.0], per_device_train_batch_size=4, gradient_accumulation_steps=4,
                    num_train_epochs=1, max_length=640, lr_scheduler_type="cosine", warmup_steps=0.05,
                    eval_strategy="no"),
    train_dataset=pair_rows(dpo_rows),
    eval_dataset=pair_rows(dpo_eval),
    processing_class=tokenizer,
)
t0 = time.time(); dpo_trainer.train(); print(f"DPO took {time.time() - t0:.0f}s")
dpo_metrics = dpo_trainer.evaluate()
print({k: round(v, 3) for k, v in dpo_metrics.items() if "reward" in k})
RESULTS["dpo_trainer_eval"] = dpo_metrics
model.save_pretrained("checkpoints/final_dpo_adapter")
tokenizer.save_pretrained("checkpoints/final_dpo_adapter")
evaluate_stage("dpo")

# %% [markdown]
# ## Step 6: Talk to the assistant, and compare the stages

# %%
for q in ["What sholde a pilgrym brynge upon a longe jorney?", "How do I keep bread from going stale?",
          "Who was the best knight of the Round Table?"]:
    print(f"Q: {q}\nA: {answer_all([q])[0]}\n")

stages = [s for s in ("base", "cpt", "sft", "dpo") if s in RESULTS]
print(f"{'':28s}" + "".join(f"{s:>9s}" for s in stages))
for k in ("heldout_ppl", "me_markers", "me_share", "modern_rate", "stopped", "mean_words", "prefers_me_over_modern",
          "prefers_me_over_anachronistic"):
    print(f"{k:28s}" + "".join(f"{RESULTS[s][k]:9.3f}" for s in stages))

# %%
import matplotlib.pyplot as plt

BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
panels = [("heldout_ppl", "Held-out perplexity (lower is better)"),
          ("me_markers", "Middle English marker words"),
          ("modern_rate", "Answers with a modern word"),
          ("prefers_me_over_modern", "Prefers the Middle English answer")]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, (key, title) in zip(axes, panels):
    vals = [RESULTS[s][key] for s in stages]
    bars = ax.bar(stages, vals, color=BLUE, width=0.6)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.2f}" if v < 10 else f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.margins(y=0.15)
fig.suptitle("Qwen2.5-1.5B after each stage (held-out questions and passages)", x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig("results/stages.png", dpi=150)
plt.show()

# %% [markdown]
# ## Step 7: Merge the adapter and export to GGUF (`Q4_K_M`)
# The adapter was trained against the 4-bit base, and is merged into the 16-bit base here (the usual QLoRA practice).
# Set `PATHB_MERGE=0` to skip this step.

# %%
import shutil
shutil.make_archive("pathb_adapter_and_results", "zip", ".", "checkpoints/final_dpo_adapter")
with __import__("zipfile").ZipFile("pathb_adapter_and_results.zip", "a") as z:
    for f in os.listdir("results"):
        z.write(f"results/{f}")
print("Wrote pathb_adapter_and_results.zip")

if MERGE_AND_GGUF:
    from peft import PeftModel
    del model, cpt_trainer, sft_trainer, dpo_trainer
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="auto")
    init_im_end(base)  # the same <|im_end|> embedding the adapter was trained with
    merged = PeftModel.from_pretrained(base, "checkpoints/final_dpo_adapter").merge_and_unload()
    merged.generation_config.eos_token_id = STOP_IDS
    merged.save_pretrained("middle_english_1.5b_merged")
    tokenizer.save_pretrained("middle_english_1.5b_merged")
    !git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
    !pip install -q -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
    !python llama.cpp/convert_hf_to_gguf.py middle_english_1.5b_merged --outfile middle-english-1.5b-f16.gguf --outtype f16
    !cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF > /dev/null && cmake --build llama.cpp/build --target llama-quantize -j > /dev/null
    !./llama.cpp/build/bin/llama-quantize middle-english-1.5b-f16.gguf middle-english-1.5b-q4_k_m.gguf Q4_K_M
