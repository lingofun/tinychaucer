"""Does TinyChaucer Assistant think? Asks the published model (Ollama) and, for contrast, Qwen3-1.7B
(a thinking model of about the same size) the same multi-step questions, greedy (temperature 0).

    ollama pull zwfiles/tinychaucer-assistant && ollama pull qwen3:1.7b
    python docs/tutorial_path_b/thinking_test.py      # writes figures/thinking_test.json
"""
import json, time, urllib.request
from pathlib import Path

URL = "http://localhost:11434/api/chat"
QUESTIONS = [
    ("A pilgrym walketh twelve myle eche day. How many myles walketh he in seven dayes?", "84"),
    ("I have three loves of breed and I yeve half of hem to a pore man. How many loves have I lefte?", "1.5"),
    ("If Estre falleth on the fourthe day of Aprille, on what day falleth the Sonday next after?", "11 April"),
    # the same kind of problem in modern English, to separate "can it reason" from "can it read Middle English"
    ("I have 3 loaves of bread and give half of them to a poor man. How many loaves do I have left?", "1.5"),
    ("If 5 millers grind 5 bushels of wheat in 5 hours, how many hours do 100 millers need to grind 100 bushels?", "5"),
]
SUFFIX = " Thenk stap by stap er thou answere."


def chat(model, question, think=None):
    body = {"model": model, "stream": False, "messages": [{"role": "user", "content": question}],
            "options": {"temperature": 0, "seed": 0, "num_predict": 6144}}
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        return {"error": json.load(e)["error"]}
    m = r["message"]
    return {"thinking": m.get("thinking", ""), "answer": m["content"], "tokens": r.get("eval_count"),
            "seconds": round(time.time() - t0, 1)}


out = []
for q, gold in QUESTIONS:
    row = {"question": q, "gold": gold,
           "assistant": chat("zwfiles/tinychaucer-assistant", q),
           "assistant_think_true": chat("zwfiles/tinychaucer-assistant", q, think=True),
           "assistant_step_by_step": chat("zwfiles/tinychaucer-assistant", q + SUFFIX),
           "qwen3_no_think": chat("qwen3:1.7b", q, think=False),
           "qwen3_think": chat("qwen3:1.7b", q, think=True)}
    out.append(row)
    print(json.dumps(row, ensure_ascii=False, indent=1)[:3000], flush=True)
dest = Path(__file__).resolve().parent / "figures" / "thinking_test.json"
dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", dest)
