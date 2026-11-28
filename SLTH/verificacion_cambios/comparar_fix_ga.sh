#!/usr/bin/env bash
# Reproduce el crash de GA+Tabu+NSGA-II sin el fix y verifica el fix (ver NOTAS_PRESENTACION_PROFESOR.md, seccion 4).
#
# Uso:  bash SLTH/verificacion_cambios/comparar_fix_ga.sh [COMMIT_SIN_FIX] [DIR_TRABAJO] [optuna|1k]
#   COMMIT_SIN_FIX  commit cuyo ga_tabu_nsga2.py NO tiene el fix (por defecto 9b4650c)
#   DIR_TRABAJO     por defecto /tmp/slth_cmp_ga
# El arbol "con fix" es el codigo actual del repo (working tree).
set -euo pipefail
AQUI="$(cd "$(dirname "$0")" && pwd)"
SLTH="$(cd "$AQUI/.." && pwd)"
BASE="${1:-9b4650c}"
W="${2:-/tmp/slth_cmp_ga}"
MODO="${3:-optuna}"
PY="${PYTHON:-$SLTH/.venv/bin/python}"

rm -rf "$W" && mkdir -p "$W/nofix" "$W/fix"
for t in nofix fix; do
  rsync -a --exclude .venv --exclude results --exclude logs --exclude verificacion_optimizacion \
        --exclude verificacion_cambios --exclude '*.log' "$SLTH/" "$W/$t/"
done
git -C "$SLTH" show "$BASE:SLTH/src/ga_tabu_nsga2.py" > "$W/nofix/src/ga_tabu_nsga2.py"
for t in nofix fix; do
  (cd "$W/$t" && "$PY" -I "$AQUI/barrido_ga_crash.py" "$MODO" 2>&1 | grep '^(' > "$W/$t.txt") &
done
wait
"$PY" -I "$AQUI/comparar_barrido.py" "$W/nofix.txt" "$W/fix.txt"
