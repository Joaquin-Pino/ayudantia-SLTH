"""Compara los resultados de las carpetas <dir>/old_out y <dir>/new_out (salida de comparar_optimizacion.sh).

Uso:  python comparar_resultados.py <dir_trabajo>
Compara, por metodo: (1) todas las columnas de results_csv_individual.csv salvo tiempo/memoria y mask_path
(que solo apunta a la carpeta de cada version) y (2) cada archivo .pt completo (mascara final, trace entero,
hiperparametros, semillas) ignorando los campos de tiempo del trace. Los .pt los genero el propio experimento
(archivos propios), por eso se cargan con weights_only=False.
"""
import glob, os, sys
import pandas as pd
import torch

S = sys.argv[1]
METODOS = ['1-experiment_gls_wdbc', '2-experiment_ss_wdbc', '3-experiment_ga_tabu_nsga2_wdbc']
TIEMPO = ('time', 'memory', 'timestamp', 'seconds', '_mb')


def same(x, y):
    if torch.is_tensor(x):
        return torch.is_tensor(y) and torch.equal(x, y)
    if isinstance(x, dict):
        return all(k in y and same(x[k], y[k]) for k in x if 'time' not in str(k).lower())
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(same(i, j) for i, j in zip(x, y))
    return bool(x == y)


todo_ok = True
for n in METODOS:
    o = pd.read_csv(f'{S}/old_out/{n}/results_csv_individual.csv')
    w = pd.read_csv(f'{S}/new_out/{n}/results_csv_individual.csv')
    omit = [c for c in o.columns if any(k in c.lower() for k in TIEMPO)] + ['mask_path']
    cols = [c for c in o.columns if c not in omit]
    key = [c for c in ['architecture', 'arch', 'sparsity', 'seed_model', 'seed_search', 'replica', 'rep'] if c in cols]
    o2 = o[cols].sort_values(key).reset_index(drop=True)
    w2 = w[cols].sort_values(key).reset_index(drop=True)
    dist = [c for c in cols if not o2[c].equals(w2[c])] if o2.shape == w2.shape else ['FORMA']
    mo = sorted(glob.glob(f'{S}/old_out/{n}/masks_dir/*.pt'))
    mw = sorted(glob.glob(f'{S}/new_out/{n}/masks_dir/*.pt'))
    nombres = [os.path.basename(a) for a in mo] == [os.path.basename(a) for a in mw]
    eq = sum(same(torch.load(a, weights_only=False), torch.load(b, weights_only=False))
             for a, b in zip(mo, mw)) if nombres else 0
    t_o, t_w = o['time_seconds'].sum(), w['time_seconds'].sum()
    ok = (not dist) and nombres and eq == len(mo)
    todo_ok &= ok
    print(f"{n}: filas={len(o)} | columnas distintas: {dist or 'ninguna'} | .pt identicos {eq}/{len(mo)} | "
          f"tiempo {t_o:.0f}s -> {t_w:.0f}s ({t_o / t_w:.1f}x) | {'IDENTICO' if ok else 'DIFERENTE'}")
print('RESULTADO GLOBAL:', 'los tres metodos dan resultados identicos' if todo_ok else 'HAY DIFERENCIAS')
