#!/usr/bin/env bash
# Run the notebook on a Colab L4 through the Colab CLI, fetch the artifacts, release the VM.
set -uo pipefail
C=~/venvs/colab-cli/bin/colab
mkdir -p "$(dirname "$0")/../runs/${RUN:-colab}" && cp "$(dirname "$0")/../tinychaucer.ipynb" "$(dirname "$0")/../runs/${RUN:-colab}/"
cd "$(dirname "$0")/../runs/${RUN:-colab}"
S=tinychaucer-${RUN:-colab}
echo "== new session $(date -Is)"
$C new -s $S --gpu "${GPU:-L4}" || exit 1
$C status -s $S
echo "== exec $(date -Is)"
$C exec -s $S -f tinychaucer.ipynb --timeout 0 ${EPOCHS:+--env TINYCHAUCER_EPOCHS=$EPOCHS}
rc=$?
echo "== exec rc=$rc $(date -Is)"
$C download -s $S /content/tinychaucer-15m.zip ./tinychaucer-15m.zip && echo "== downloaded"
$C log -s $S -o session_log.md
[ "${KEEP:-0}" = 1 ] || $C stop -s $S
echo "== done $(date -Is)"
