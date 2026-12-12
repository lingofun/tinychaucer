# Path B: Building a Middle English Assistant (CPT → SFT → DPO → GGUF)

This guide walks you through the **modern production adaptation pipeline** on a single Google Colab GPU (T4, L4, or A100). Instead of training from random weights, you start from a strong **1.5B–3B open base model** and specialize it into a conversational 14th-century Middle English assistant.

## What You Will Experience
1. **Continued Pretraining (CPT):** Teaching the base model authentic Middle English vocabulary, grammar, and spelling via QLoRA on public-domain prose.
2. **Synthetic Data Creation (`MultiSynt`-style):** Structuring medieval Q&A pairs (farming, cooking, travel, guild life) with a chat template.
3. **Supervised Fine-Tuning (SFT):** Training the model to follow instructions in Middle English using assistant-only loss masking.
4. **Preference Alignment (DPO):** Using Direct Preference Optimization to steer the model away from modern anachronisms and toward natural Middle English prose.
5. **Local Deployment:** Merging the LoRA adapter and exporting to **GGUF** (`Q4_K_M`) to run locally with `llama.cpp` or Ollama.

---

## Step 1: Colab Environment Setup

Select a **T4 GPU** (or L4/A100) in Google Colab and install the Hugging Face post-training stack:

```bash
!pip install -q torch transformers datasets accelerate peft bitsandbytes trl
```

---

## Step 2: Load a 1.5B Base Model in 4-Bit (QLoRA)

We use `Qwen/Qwen2.5-1.5B` (Apache 2.0) because it fits comfortably on a free 15 GB Colab T4 GPU with room for gradients and KV cache.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_ID = "Qwen/Qwen2.5-1.5B"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

---

## Step 3: Stage 1 — Continued Pretraining (CPT) on Middle English Prose

We download public-domain Middle English prose (*Le Morte d'Arthur* and *The Forme of Cury*) and run a short Continued Pretraining pass so the model internalizes Middle English phrasing before we teach it to chat.

```python
import re
import urllib.request
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

URLS = [
    "https://www.gutenberg.org/cache/epub/1251/pg1251.txt",  # Le Morte d'Arthur Vol 1
    "https://www.gutenberg.org/cache/epub/8102/pg8102.txt",  # The Forme of Cury (recipes)
]

chunks = []
for url in URLS:
    raw = urllib.request.urlopen(url).read().decode("utf-8", errors="ignore")
    start = re.search(r"\*\*\* START OF.*?\*\*\*", raw)
    end = re.search(r"\*\*\* END OF.*?\*\*\*", raw)
    clean = raw[start.end() if start else 0 : end.start() if end else len(raw)].strip()
    # Split into ~1,500-character passages
    for i in range(0, len(clean), 1500):
        passage = clean[i : i + 1500].strip()
        if len(passage) > 300:
            chunks.append({"text": passage})

cpt_dataset = Dataset.from_list(chunks[:600])  # Cap at 600 passages for a fast Colab run
print(f"CPT passages: {len(cpt_dataset)}")

cpt_args = SFTConfig(
    output_dir="checkpoints/cpt_middle_english",
    max_length=512,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,          # Lower LR for CPT to avoid catastrophic forgetting
    num_train_epochs=1,
    logging_steps=10,
    fp16=True,
    save_strategy="no",
    report_to="none",
)

cpt_trainer = SFTTrainer(
    model=model,
    train_dataset=cpt_dataset,
    processing_class=tokenizer,
    args=cpt_args,
)
cpt_trainer.train()
model.save_pretrained("checkpoints/cpt_adapter")
```

---

## Step 4: Stage 2 — Supervised Fine-Tuning (SFT) on Medieval Q&A

Now we teach the model to act as a helpful 14th-century English companion. Below is a small starter dataset—for a real run, expand this to **1,000–5,000 examples** (you can generate synthetic pairs using a frontier LLM, then filter out modern words like *computer*, *electricity*, or *supermarket*).

```python
sft_examples = [
    {
        "messages": [
            {"role": "system", "content": "Thou art a wise clerk of fourteenth-century Engelond. Answere alle questiouns in trewe Middel Englissh prose."},
            {"role": "user", "content": "How shal I kepe myn apples fresh thurgh the wynter?"},
            {"role": "assistant", "content": "Take thyne apples whan they been drye and withoute blemish. Leye hem upon clene straw in a coold, drye cellar, so that noon toucheth another. Thus shul they endure wel into the monthe of Marche."},
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Thou art a wise clerk of fourteenth-century Engelond. Answere alle questiouns in trewe Middel Englissh prose."},
            {"role": "user", "content": "What remedye is good for a sore throte in colde weder?"},
            {"role": "assistant", "content": "Boile hony with clene water and a litel sage. Drynke therof warm at morwe and at eve, and kepe thy nekke wel wrapped in wollen cloth ageynst the wynd."},
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Thou art a wise clerk of fourteenth-century Engelond. Answere alle questiouns in trewe Middel Englissh prose."},
            {"role": "user", "content": "How many myles is it fro Londoun unto Caunterbury?"},
            {"role": "assistant", "content": "It is nigh sixty myles by the olde wey thurgh Kent. A man on horsbak may ryde it in two dayes, or three if the rodes be foul with reyn."},
        ]
    },
    # Tip: Load a JSONL file of 1,000+ synthetic Middle English Q&A pairs here for strong results
]

# Repeat starter set slightly just to verify the SFT loop runs end-to-end
sft_dataset = Dataset.from_list(sft_examples * 20)

# Set a simple ChatML template if the base tokenizer lacks one
if not tokenizer.chat_template:
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )

sft_args = SFTConfig(
    output_dir="checkpoints/sft_middle_english",
    max_length=512,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    num_train_epochs=2,
    logging_steps=5,
    fp16=True,
    save_strategy="no",
    report_to="none",
)

sft_trainer = SFTTrainer(
    model=model,
    train_dataset=sft_dataset,
    processing_class=tokenizer,
    args=sft_args,
)
sft_trainer.train()
model.save_pretrained("checkpoints/sft_adapter")
```

---

## Step 5: Stage 3 — Preference Alignment with DPO

**Direct Preference Optimization (DPO)** teaches the model to prefer authentic Middle English prose (`chosen`) over anachronistic or overly modern responses (`rejected`).

```python
from trl import DPOTrainer, DPOConfig

dpo_examples = [
    {
        "prompt": "How sholde I bake good breed for myn houshold?",
        "chosen": "Take clene whete flour, warm water, a litel salt, and good berme. Knede the dogh til it be smothe, lete it ryse by the fyr, and bake it in a hot oven til the crust be broun.",
        "rejected": "Preheat your oven to 400 degrees Fahrenheit, mix bread flour with instant yeast in a stand mixer, and bake for 35 minutes.",
    },
    {
        "prompt": "What is the beste tyme to sowe barly?",
        "chosen": "Sowe thy barly in the springtyme, in Marche or early Aprille, whan the frost hath departed and the erthe is drye ynogh for the plough.",
        "rejected": "Check your local USDA hardiness zone and weather app before planting spring barley.",
    },
]

dpo_dataset = Dataset.from_list(dpo_examples * 15)

dpo_args = DPOConfig(
    output_dir="checkpoints/dpo_middle_english",
    beta=0.1,                    # Controls how strongly the model stays close to SFT
    learning_rate=5e-5,          # Always use a much lower LR for DPO than SFT
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    logging_steps=5,
    fp16=True,
    save_strategy="no",
    report_to="none",
)

dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,              # TRL automatically uses the frozen base weights as ref_model for PEFT
    args=dpo_args,
    train_dataset=dpo_dataset,
    processing_class=tokenizer,
)
dpo_trainer.train()
model.save_pretrained("checkpoints/final_dpo_adapter")
```

---

## Step 6: Test Your Middle English Assistant

```python
model.eval()
messages = [
    {"role": "system", "content": "Thou art a wise clerk of fourteenth-century Engelond. Answere alle questiouns in trewe Middel Englissh prose."},
    {"role": "user", "content": "What sholde a pilgrym brynge upon a longe jorney?"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )

print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## Step 7: Merge & Export to GGUF for Local Deployment

Once you're happy with your adapter, merge it back into FP16 weights and convert it to a quantized GGUF file using `llama.cpp` so you can run it locally on your laptop or desktop.

```python
from peft import PeftModel

# Reload base model in FP16 on CPU/GPU and merge the final LoRA adapter
base_fp16 = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto")
merged = PeftModel.from_pretrained(base_fp16, "checkpoints/final_dpo_adapter")
merged = merged.merge_and_unload()

merged.save_pretrained("middle_english_1.5b_merged")
tokenizer.save_pretrained("middle_english_1.5b_merged")
```

Convert to **GGUF (`Q4_K_M`)** using `llama.cpp`:

```bash
!git clone --depth 1 https://github.com/ggml-org/llama.cpp
!pip install -q -r llama.cpp/requirements.txt
!python llama.cpp/convert_hf_to_gguf.py middle_english_1.5b_merged \
    --outfile middle-english-1.5b-f16.gguf \
    --outtype f16
!cmake -B llama.cpp/build llama.cpp && cmake --build llama.cpp/build --target llama-quantize -j
!./llama.cpp/build/bin/llama-quantize middle-english-1.5b-f16.gguf middle-english-1.5b-q4_k_m.gguf Q4_K_M
```

You can now download `middle-english-1.5b-q4_k_m.gguf` (~1 GB) and run it locally with `llama-cli` or import it into Ollama!