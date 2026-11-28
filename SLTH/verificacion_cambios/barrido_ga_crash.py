"""Barrido que reproduce el crash de GA+Tabu+NSGA-II (hijos sin evaluar cuando se agota el presupuesto).

Uso (desde la raiz SLTH/ del arbol a probar, con el python del venv):
    python barrido_ga_crash.py optuna     # hiperparametros tipo Optuna: 2 arquitecturas x 3 semillas x 3 presupuestos
    python barrido_ga_crash.py 1k         # hiperparametros del config 1k, presupuestos 1000..1333
Imprime una tupla por corrida: (arquitectura, semilla, max_evals, 'ok'|'CRASH', ...). Se corre en un arbol SIN el fix
y en otro CON el fix y se comparan con comparar_barrido.py (o usar comparar_fix_ga.sh, que hace todo).
"""
import os, sys
sys.path.insert(0, 'src')
from data_loader import load_dataset
from model import build_mlp
from mask import create_mask
from ga_tabu_nsga2 import run_ga_tabu_nsga2_experiment

modo = sys.argv[1] if len(sys.argv) > 1 else 'optuna'
_, X_val, X_test, _, y_val, y_test, _ = load_dataset(
    'wdbc', seed_split=300, train_ratio=0.0, val_ratio=0.5, test_ratio=0.5, path='data/breast_cancer/wdbc.data')

if modo == 'optuna':
    P = dict(pop_size=60, max_generations=150, mutation_rate=0.0033, crossover_rate=0.85, tournament_size=2,
             min_sparsity=0.1, max_sparsity=0.9, tabu_tenure=3, tabu_max_iter=50, tabu_max_no_improve=25,
             apply_tabu_every=20)
    casos = [(a, s, me) for a in ([30, 128, 2], [30, 256, 128, 2]) for s in (45, 47, 200) for me in (1000, 3000, 10000)]
else:
    P = dict(pop_size=50, max_generations=100, mutation_rate=0.01, crossover_rate=0.9, tournament_size=2,
             min_sparsity=0.1, max_sparsity=0.9, tabu_tenure=5, tabu_max_iter=20, tabu_max_no_improve=10,
             apply_tabu_every=10)
    casos = [([30, 128, 2], 200, me) for me in (1000, 1010, 1025, 1050, 1075, 1100, 1137, 1200, 1250, 1333)]

for arch, seed, me in casos:
    model = build_mlp(arch, seed_model=100)
    m0 = create_mask(model.get_weight_shapes(), sparsity=0.5, per_layer=True, seed=seed)
    try:
        r = run_ga_tabu_nsga2_experiment(model=model, mask_init=m0, X_val=X_val, y_val=y_val, X_test=X_test,
                                         y_test=y_test, max_evals=me, plot_convergence=False, seed=seed,
                                         verbose=False, **P)
        print((str(arch), seed, me, 'ok', r.get('acc_explore'), r.get('acc_test'), r.get('final_hv')), flush=True)
    except Exception as e:
        print((str(arch), seed, me, 'CRASH', type(e).__name__), flush=True)
