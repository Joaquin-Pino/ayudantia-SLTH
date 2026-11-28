"""Mide pico de memoria y milisegundos por evaluacion de cada metodo (GLS, SS, GA) con los hiperparametros del config 10k.

Uso (desde la raiz SLTH/):  python verificacion_cambios/medir_recursos_metodos.py <grandes|chicas> [dir_trabajo] [hilos=2]
  grandes = R4 y R5 ([30,512,256,128,2], [30,1024,512,256,128,2]) | chicas = R1 y R2 ([30,128,2], [30,256,128,2])
Corre 1 replica, densidad 0.3 y 2000 evaluaciones por arquitectura, en un proceso por metodo, con OMP_NUM_THREADS=hilos.
El pico de memoria (RSS maximo) es el del proceso entero; los ms/evaluacion salen de time_seconds / evaluaciones.
Extrapolar a un experimento completo requiere sumar el logger de llamadas (ver medir_memoria_logger.py).
"""
import os, subprocess, sys, tempfile
import pandas as pd
import yaml

modo = sys.argv[1] if len(sys.argv) > 1 else 'grandes'
work = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='slth_recursos_')
hilos = sys.argv[3] if len(sys.argv) > 3 else '2'
archs = ([[30, 512, 256, 128, 2], [30, 1024, 512, 256, 128, 2]] if modo == 'grandes'
         else [[30, 128, 2], [30, 256, 128, 2]])
ENVOLTURA = ("import resource, runpy, sys\nsys.path.insert(0, 'src')\nsys.argv = ['src/run_experiment.py', sys.argv[1]]\n"
             "try:\n    runpy.run_path('src/run_experiment.py', run_name='__main__')\n"
             "finally:\n    print('PICO_RSS_MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)\n")
for n in ['1-experiment_gls_wdbc', '2-experiment_ss_wdbc', '3-experiment_ga_tabu_nsga2_wdbc']:
    c = yaml.safe_load(open(f'configs/10k/wdbc/{n}.yaml'))
    c['architectures'], c['sparsities'], c['num_replicas'] = archs, [0.3], 1
    for k in ('GLS', 'SS', 'GA_TABU_NSGA2'):
        if k in c:
            c[k]['max_evals'] = 2000
    base = f'{work}/{n}'
    c['output'] = {k: f'{base}/{k}' + ('.csv' if k == 'results_csv' else '') for k in
                   ['results_csv', 'masks_dir', 'plots_dir', 'logs_dir']}
    cfg = f'{work}/{n}.yaml'
    yaml.safe_dump(c, open(cfg, 'w'))
    env = dict(os.environ, OMP_NUM_THREADS=hilos, MKL_NUM_THREADS=hilos)
    out = subprocess.run([sys.executable, '-c', ENVOLTURA, cfg], env=env, capture_output=True, text=True).stdout
    pico = [l for l in out.splitlines() if l.startswith('PICO_RSS_MB')]
    d = pd.read_csv(f'{base}/results_csv_individual.csv')
    ev = [x for x in d.columns if 'eval' in x.lower()][0]
    print(f'{n}: pico de memoria {pico[0].split()[1] if pico else "?"} MB')
    for _, r in d.iterrows():
        print(f"   {r['architecture']}: {1000 * r['time_seconds'] / r[ev]:.2f} ms/evaluacion ({int(r[ev])} evals, {r['time_seconds']:.0f} s)")
