"""Merge the final DPO adapter into the 16-bit Qwen2.5-1.5B base (Step 7 of the guide), on CPU.

Usage: python merge_export.py <adapter dir> <out dir>
Then: convert_hf_to_gguf.py <out dir> --outtype f16, and llama-quantize ... Q4_K_M (see path_b/README.md).
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

adapter, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(adapter)            # saved after SFT: eos = <|im_end|>, Qwen's chat template
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16)
# Training gave <|im_end|> the embedding of <|endoftext|> (see the notebook, Step 2); the merged model needs the same.
emb = base.get_input_embeddings().weight
with torch.no_grad():
    emb[tok.convert_tokens_to_ids("<|im_end|>")] = emb[tok.convert_tokens_to_ids("<|endoftext|>")]
assert base.get_output_embeddings().weight.data_ptr() == emb.data_ptr(), "expected tied embeddings"
merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
merged.generation_config.eos_token_id = stop
merged.generation_config.pad_token_id = tok.pad_token_id
merged.config.eos_token_id = stop[0]
merged.save_pretrained(out)
tok.save_pretrained(out)
print("merged ->", out, "| eos", tok.eos_token, stop)
