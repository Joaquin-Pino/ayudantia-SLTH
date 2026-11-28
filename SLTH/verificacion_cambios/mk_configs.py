"""Genera las configs recortadas de la comparacion antes/despues de la optimizacion.

Uso (desde la raiz SLTH/ del arbol que se va a correr):
    python mk_configs.py <arbol: old|new> <dir_trabajo>
Escribe <dir_trabajo>/<arbol>_<nombre>.yaml y las salidas van a <dir_trabajo>/<arbol>_out/<nombre>/.
Recorta cada config 1k de WDBC a 2 arquitecturas, densidades {0.1, 0.3}, 2 replicas, sin baselines.
"""
import glob, os, sys
import yaml

tree, work = sys.argv[1], os.path.abspath(sys.argv[2])
for f in sorted(glob.glob('configs/1k/wdbc/*.yaml')):
    c = yaml.safe_load(open(f))
    c['architectures'] = [[30, 128, 2], [30, 256, 128, 2]]
    c['sparsities'] = [0.1, 0.3]
    c['num_replicas'] = 2
    c['baselines'] = {'random_mask': {'enabled': False, 'num_repetitions': 1},
                      'magnitude_mask': {'enabled': False, 'local_search_iterations': 1}}
    name = os.path.basename(f).replace('.yaml', '')
    base = f"{work}/{tree}_out/{name}"
    c['output'] = {k: f"{base}/{k}" + ('.csv' if k == 'results_csv' else '')
                   for k in ['results_csv', 'masks_dir', 'plots_dir', 'logs_dir']}
    c['logging'] = {'verbose': False, 'save_masks': True, 'save_traces': True, 'plot_convergence': False}
    out = f"{work}/{tree}_{name}.yaml"
    yaml.safe_dump(c, open(out, 'w'))
    print(out)
