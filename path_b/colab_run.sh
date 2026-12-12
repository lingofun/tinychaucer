#!/usr/bin/env bash
# Path B on a Colab GPU via the Colab CLI: upload the Q&A data, run the notebook, fetch the adapter + results.
# Env: GPU (L4), S (session name; reused if it exists), DATA (dir with sft_train/dpo_train/eval.jsonl + vocab.json),
#      SMOKE=1 (a few steps of everything), MERGE=0 (skip merge+GGUF), KEEP=1 (keep the VM)
set -uo pipefail
C=~/venvs/colab-cli/bin/colab
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="$(cd "${DATA:-$HERE/data/qa}" && pwd)"
RUN="$HERE/../runs/pathb-${RUN:-main}"; mkdir -p "$RUN"; cp "$HERE/tinychaucer_assistant.ipynb" "$RUN/"
cd "$RUN"
S=${S:-pathb}
$C sessions 2>/dev/null | grep -q "^\[$S\]" || $C new -s $S --gpu "${GPU:-L4}" || exit 1
echo "== upload $(date -Is)"
echo "import os; os.makedirs('/content/data/qa', exist_ok=True)" | $C exec -s $S >/dev/null
for f in sft_train.jsonl dpo_train.jsonl eval.jsonl vocab.json; do $C upload -s $S "$DATA/$f" "/content/data/qa/$f" || exit 1; done
echo "== exec $(date -Is)"
$C exec -s $S -f tinychaucer_assistant.ipynb --timeout 0 --env PATHB_SMOKE=${SMOKE:-0} --env PATHB_MERGE=${MERGE:-1}
echo "== exec rc=$? $(date -Is)"
$C download -s $S /content/pathb_adapter_and_results.zip ./pathb_adapter_and_results.zip && echo "== downloaded"
[ "${KEEP:-0}" = 1 ] || $C stop -s $S
echo "== done $(date -Is)"
