# Runs in the Path B notebook's kernel after the main run: re-score every stage with the Middle English marker metric,
# then retry DPO from the SFT adapter with gentler settings, since DPO at lr 5e-5 over-optimised (held-out perplexity
# 48 -> 114, chosen log-probs fell too). Each variant is evaluated exactly like the stages.
import gc, json, torch
from peft import PeftModel
from trl import DPOTrainer, DPOConfig

vocab = json.load(open("data/qa/vocab.json", encoding="utf-8"))
MARKERS = ME_VOCAB - set(vocab["modern_vocab"])

def score_answers(answers):
    shares, markers, modern, lengths = [], [], 0, []
    for a in answers:
        ws = [w.lower() for w in WORD.findall(a)]
        shares.append(sum(w in ME_VOCAB for w in ws) / max(1, len(ws)))
        markers.append(sum(w in MARKERS for w in ws) / max(1, len(ws)))
        modern += any(w in MODERN for w in ws)
        lengths.append(len(ws))
    return {"me_markers": sum(markers) / len(markers), "me_share": sum(shares) / len(shares),
            "modern_rate": modern / len(answers), "mean_words": sum(lengths) / len(lengths)}

REFERENCE = score_answers([r["reference"] for r in eval_rows])
print("reference", {k: round(v, 3) for k, v in REFERENCE.items()})
for st, ans in SAMPLES.items():
    RESULTS[st].update(score_answers(ans))
    print(st, "me_markers", round(RESULTS[st]["me_markers"], 3))

for name in ("cpt_trainer", "sft_trainer", "dpo_trainer"):
    globals().pop(name, None)
VARIANTS = {
    "dpo_lr5e-6": dict(learning_rate=5e-6),
    "dpo_rpo_lr2e-5": dict(learning_rate=2e-5, loss_type=["sigmoid", "sft"], loss_weights=[1.0, 1.0]),
}
for vname, kw in VARIANTS.items():
    del model; gc.collect(); torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto", dtype=DTYPE)
    base = prepare_model_for_kbit_training(base)
    model = PeftModel.from_pretrained(base, "checkpoints/sft_adapter", is_trainable=True)
    trainer = DPOTrainer(model=model, ref_model=None, processing_class=tokenizer,
                         train_dataset=pair_rows(dpo_rows), eval_dataset=pair_rows(dpo_eval),
                         args=train_args(DPOConfig, f"checkpoints/{vname}", beta=0.1, per_device_train_batch_size=4,
                                         gradient_accumulation_steps=4, num_train_epochs=1, max_length=640,
                                         lr_scheduler_type="cosine", warmup_steps=0.05, eval_strategy="no", **kw))
    t0 = time.time(); trainer.train(); print(f"{vname} took {time.time() - t0:.0f}s")
    m = trainer.evaluate(); print(vname, {k: round(v, 3) for k, v in m.items() if "reward" in k})
    RESULTS[f"{vname}_trainer_eval"] = m
    model.save_pretrained(f"checkpoints/{vname}"); tokenizer.save_pretrained(f"checkpoints/{vname}")
    del trainer
    evaluate_stage(vname)

json.dump({"results": RESULTS, "reference": REFERENCE, "samples": SAMPLES, "questions": QUESTIONS},
          open("results/eval.json", "w"), ensure_ascii=False, indent=1)
import shutil, zipfile
with zipfile.ZipFile("/content/pathb_sweep.zip", "w") as z:
    for v in VARIANTS:
        for f in os.listdir(f"checkpoints/{v}"):
            if not f.startswith("checkpoint"):
                z.write(f"checkpoints/{v}/{f}")
    for f in os.listdir("checkpoints/sft_adapter"):
        z.write(f"checkpoints/sft_adapter/{f}")
    z.write("results/eval.json")
print("SWEEP DONE")
