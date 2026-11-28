#!/bin/bash
# Lanza los experimentos 50k (GLS, SS partido en R1/R2/R3, GA), espera a que terminen todos
# y apaga el PC. Para cancelar el apagado: touch logs/cancelar_apagado (hay 120 s de gracia).
# Debe ejecutarse envuelto en systemd-inhibit para que el PC no suspenda/hiberne mientras corre.
cd "$(dirname "$0")"
PY=.venv/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
rm -f logs/cancelar_apagado
echo "inicio: $(date '+%F %T')  commit: $(git rev-parse --short HEAD)" > logs/exp_50k_inicio.txt
declare -A P
for n in "gls:1-experiment_gls_wdbc" "ss_R1:2-experiment_ss_wdbc_R1" "ss_R2:2-experiment_ss_wdbc_R2" \
         "ss_R3:2-experiment_ss_wdbc_R3" "ga:3-experiment_ga_tabu_nsga2_wdbc"; do
  nombre=${n%%:*}; cfg=${n#*:}
  $PY -u src/run_experiment.py configs/50k/wdbc/$cfg.yaml > logs/exp_${nombre}_50k.log 2>&1 &
  P[$nombre]=$!
done
for k in "${!P[@]}"; do wait ${P[$k]}; echo "$k termino (codigo $?) a las $(date '+%F %T')" >> logs/exp_50k_inicio.txt; done
echo "todos terminaron: $(date '+%F %T'); apagando en 120 s salvo logs/cancelar_apagado" >> logs/exp_50k_inicio.txt
sleep 120
if [ -e logs/cancelar_apagado ]; then echo "apagado cancelado" >> logs/exp_50k_inicio.txt; exit 0; fi
systemctl poweroff || echo "poweroff fallo (permisos?)" >> logs/exp_50k_inicio.txt
