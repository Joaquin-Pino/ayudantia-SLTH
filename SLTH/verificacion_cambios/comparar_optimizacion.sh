#!/usr/bin/env bash
# Verifica que la optimizacion de velocidad (commit c154056: src/mask.py y src/scatter_search.py) no cambia
# los resultados de GLS, SS ni GA+Tabu+NSGA-II.
#
# Uso (desde cualquier carpeta):  bash SLTH/verificacion_cambios/comparar_optimizacion.sh [COMMIT_BASE] [DIR_TRABAJO]
#   COMMIT_BASE  commit anterior a la optimizacion (por defecto a0a6e1a)
#   DIR_TRABAJO  donde se crean las dos copias y las salidas (por defecto /tmp/slth_cmp_opt)
# Requiere el venv en SLTH/.venv (o PYTHON=/ruta/python). Tarda unos minutos (6 corridas en paralelo).
set -euo pipefail
AQUI="$(cd "$(dirname "$0")" && pwd)"
SLTH="$(cd "$AQUI/.." && pwd)"
BASE="${1:-a0a6e1a}"
W="${2:-/tmp/slth_cmp_opt}"
PY="${PYTHON:-$SLTH/.venv/bin/python}"

rm -rf "$W" && mkdir -p "$W/old" "$W/new"
for t in old new; do
  rsync -a --exclude .venv --exclude results --exclude logs --exclude verificacion_optimizacion \
        --exclude verificacion_cambios --exclude '*.log' "$SLTH/" "$W/$t/"
done
# 'old' = codigo actual pero con mask.py y scatter_search.py como estaban antes de la optimizacion.
git -C "$SLTH" show "$BASE:SLTH/src/mask.py"           > "$W/old/src/mask.py"
git -C "$SLTH" show "$BASE:SLTH/src/scatter_search.py" > "$W/old/src/scatter_search.py"
echo "Archivos que difieren entre old y new:"; diff -rq "$W/old/src" "$W/new/src" | grep -v pycache || true

for t in old new; do (cd "$W/$t" && "$PY" -I "$AQUI/mk_configs.py" "$t" "$W" > /dev/null); done
for t in old new; do
  for n in 1-experiment_gls_wdbc 2-experiment_ss_wdbc 3-experiment_ga_tabu_nsga2_wdbc; do
    (cd "$W/$t" && "$PY" -u src/run_experiment.py "$W/${t}_$n.yaml" > "$W/${t}_$n.log" 2>&1) &
  done
done
wait
"$PY" -I "$AQUI/comparar_resultados.py" "$W"
