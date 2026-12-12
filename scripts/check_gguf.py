"""Does the Ollama (GGUF) model behave like the HF checkpoint? Same prompt token counts, and greedy continuations.
Usage: python check_gguf.py <hf dir> <ollama model>[,<ollama model>...]"""
import json, sys, urllib.request
import torch
from transformers import AutoTokenizer, LlamaForCausalLM

hf_dir, models = sys.argv[1], sys.argv[2].split(",")
tok = AutoTokenizer.from_pretrained(hf_dir)
model = LlamaForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
PROMPTS = ["Whan that Aprille with his shoures soote", "And whan the knyght cam unto the castel,",
           "Take pork and seeþ it wel, and", "Þe kny3t ȝede to þe castel and toke his leue.", "Sir Launcelot said",
           "Hit is ful fair a man to bere him evene"]
N = 24
def ollama(m, p):
    req = urllib.request.Request("http://localhost:11434/api/generate", headers={"Content-Type": "application/json"},
        data=json.dumps({"model": m, "prompt": p, "raw": True, "stream": False,
                         "options": {"temperature": 0, "top_k": 1, "repeat_penalty": 1.0, "num_predict": N}}).encode())
    return json.load(urllib.request.urlopen(req, timeout=120))
same = {m: 0 for m in models}
for p in PROMPTS:
    ids = tok(p, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=N, do_sample=False, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
    ref = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    print(f"\n[{p}] HF tokens={ids.shape[1]}\n  HF     : {ref!r}")
    for m in models:
        r = ollama(m, p)
        ok = r["response"] == ref
        same[m] += ok and r["prompt_eval_count"] == ids.shape[1]
        print(f"  {m:18s} tokens={r['prompt_eval_count']} {'SAME' if ok else 'DIFF'}: {r['response']!r}")
print("\nidentical (token count + greedy text):", {m: f"{v}/{len(PROMPTS)}" for m, v in same.items()})
