"""Mide cuantos vecinos DISTINTOS genera una iteracion del Tabu Search de SS (20 vecinos), con la semilla pasada a
las funciones de reparacion (como esta hoy en src/scatter_search.py:210-213) y sin ella.

Uso (desde la raiz SLTH/):  python verificacion_cambios/medir_vecinos_ts.py
Es una replica del bucle de generacion de vecinos (mismas funciones y argumentos), no una instrumentacion del
tabu_search en plena corrida. Resultado del 2026-11-08: 2.0 vecinos distintos de 20 con semilla; 20.0 sin semilla.
"""
import os, sys
sys.path.insert(0, 'src')
from model import build_mlp
from mask import create_mask, swap_1to1, repair_mask_connectivity, ensure_input_output_path
from seeds import set_seed


def clave(m):
    return hash(tuple(x.flatten().numpy().tobytes() for x in m))


ITERS = 30
for arch in ([30, 128, 2], [30, 256, 128, 2], [30, 512, 256, 128, 2]):
    model = build_mlp(arch, seed_model=100)
    for dens in (0.1, 0.3):
        m0 = create_mask(model.get_weight_shapes(), sparsity=dens, per_layer=True, seed=200)
        res = {}
        for modo in ('con seed (actual)', 'sin seed'):
            distintos = 0
            set_seed(1000)
            cur = [m.clone() for m in m0]
            for _ in range(ITERS):
                ns = []
                for _ in range(20):
                    n = swap_1to1(cur)
                    s = 1000 if modo.startswith('con') else None
                    n = repair_mask_connectivity(n, seed=s)
                    n = ensure_input_output_path(n, seed=s)
                    ns.append(clave(n))
                distintos += len(set(ns))
                cur = swap_1to1(cur)
            res[modo] = round(distintos / ITERS, 1)
        print(arch, 'densidad', dens, '| vecinos distintos por iteracion de TS (de 20):', res)
