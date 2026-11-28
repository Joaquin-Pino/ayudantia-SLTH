"""Reproduce el crash de GA en Optuna mostrando el traceback que el `except ... return 0.0` oculta.

Uso (desde la raiz SLTH/):  python verificacion_cambios/ga_optuna_repro.py
Corre 6 trials sobre la primera arquitectura de configs/optuna_ga_tabu_nsga2_wdbc.yaml. Sin el fix (ver
comparar_fix_ga.sh para tener un arbol sin fix) algunos trials quedan en 0.0; con el fix, ninguno.
"""
import builtins, sys, traceback
sys.path.insert(0, 'src')
import yaml
import tune_optuna as t

_print = builtins.print


def p(*a, **k):
    _print(*a, **k)
    if a and isinstance(a[0], str) and 'falló' in a[0]:
        traceback.print_exc()


t.print = p
cfg = yaml.safe_load(open('configs/optuna_ga_tabu_nsga2_wdbc.yaml'))
o = cfg['optimization']
opt = t.GATabuNSGA2OptunaOptimizer(architectures=o['architectures'][:1], n_trials=6, seed_base=o['seed_base'],
                                   dataset=cfg.get('dataset'))
study = opt.optimize()
_print([(x.number, x.value) for x in study.trials])
