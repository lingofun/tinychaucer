"""HF checkpoint -> GGUF with llama.cpp's converter.

TinyChaucer's tokenizer is a byte-level BPE trained from scratch, so llama.cpp doesn't know its hash and refuses it.
Its pre-tokenizer is the plain GPT-2 byte-level regex (tokenizers' ByteLevel(use_regex=True)), so it is declared as
"gpt-2". scripts/check_gguf_tokens.py checks that llama.cpp then tokenizes exactly like the HF tokenizer.
Usage: python convert_gguf.py <llama.cpp dir> <hf dir> --outfile x.gguf --outtype f16
"""
import runpy, sys
from pathlib import Path

llama_cpp = Path(sys.argv.pop(1)).resolve()
sys.path[:0] = [str(llama_cpp), str(llama_cpp / "gguf-py")]
from conversion import base  # noqa: E402

base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "gpt-2"
sys.argv[0] = str(llama_cpp / "convert_hf_to_gguf.py")
runpy.run_path(sys.argv[0], run_name="__main__")
