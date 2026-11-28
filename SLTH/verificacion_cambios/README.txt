verificacion_cambios/  scripts que respaldan las mediciones de NOTAS_PRESENTACION_PROFESOR.md
=====================================================================================

Todos se corren con el python del venv (SLTH/.venv/bin/python, o PYTHON=/ruta/python en los .sh).
Las comparaciones crean copias temporales del repo en /tmp; no escriben nada dentro del repo.
(Nota: SLTH/verificacion_optimizacion/ es la verificacion vieja del 2026-11-01 y esta ignorada por git.)

1) Optimizacion de velocidad no cambia resultados (seccion 3.5 de las notas)
   bash SLTH/verificacion_cambios/comparar_optimizacion.sh [COMMIT_BASE=a0a6e1a] [DIR=/tmp/slth_cmp_opt]
   - Arma dos copias del codigo actual; a "old" le restaura mask.py y scatter_search.py como estaban en COMMIT_BASE.
   - Corre GLS, SS y GA con la misma config recortada (2 arquitecturas, densidades 0.1 y 0.3, 2 replicas, 1000 evals),
     6 corridas en paralelo (los tiempos son orientativos por eso).
   - comparar_resultados.py compara el CSV y cada .pt (mascara final + trace, sin campos de tiempo).
   - Resultado del 2026-11-08: 8/8 corridas identicas en los tres metodos.
   Archivos: comparar_optimizacion.sh, mk_configs.py, comparar_resultados.py

2) Crash de GA+Tabu+NSGA-II y verificacion del fix (seccion 4)
   bash SLTH/verificacion_cambios/comparar_fix_ga.sh [COMMIT_SIN_FIX=9b4650c] [DIR=/tmp/slth_cmp_ga] [optuna|1k]
   - "nofix" = codigo actual con ga_tabu_nsga2.py de COMMIT_SIN_FIX; "fix" = el codigo actual del repo.
   - Modo optuna: 18 corridas (2 arquitecturas x 3 semillas x 3 presupuestos). 2026-11-08: sin fix 9 ok / 9 crash;
     con fix 18 ok; las 9 que funcionaban dan resultados identicos.
   - Modo 1k: hiperparametros del config 1k, 10 presupuestos entre 1000 y 1333: no se reprodujo el crash.
   - Si el fix ya esta commiteado, COMMIT_SIN_FIX debe ser un commit anterior al fix.
   Archivos: comparar_fix_ga.sh, barrido_ga_crash.py, comparar_barrido.py
   python SLTH/verificacion_cambios/ga_optuna_repro.py  (desde SLTH/): reproduce el crash en Optuna con traceback.

3) El Tabu Search de SS repite vecinos (seccion 6.1)
   cd SLTH && .venv/bin/python verificacion_cambios/medir_vecinos_ts.py
   - Cuenta vecinos distintos (de 20) por iteracion de TS con y sin semilla en la reparacion.
   - Resultado del 2026-11-08: 2.0 con semilla (como esta hoy), 20.0 sin semilla, en 3 arquitecturas y 2 densidades.
   - Replica del bucle de vecinos, no una instrumentacion de tabu_search en una corrida completa.

4) Recursos para correr en una maquina chica, p. ej. EC2 c7i-flex.large de 2 vCPU y 4 GiB (ver NOTAS_RECURSOS_EC2.md)
   cd SLTH && .venv/bin/python verificacion_cambios/medir_memoria_logger.py [N_llamadas=1000000]
   - Memoria del ObjectiveFunctionLogger por llamada y pico al guardar el CSV.
   - Resultado del 2026-11-08: 0.60 KB por llamada retenida; +144 MB por millon al guardar; base del proceso ~580 MB.
   cd SLTH && .venv/bin/python verificacion_cambios/medir_recursos_metodos.py <grandes|chicas> [dir_trabajo] [hilos=2]
   - Pico de memoria y ms/evaluacion de GLS, SS y GA con los hiperparametros del config 10k (1 replica, 2000 evals).
   - Resultado del 2026-11-08 (grandes = R4 y R5): pico 778 MB (GLS), 1054 MB (SS), 1427 MB (GA) en R5.
