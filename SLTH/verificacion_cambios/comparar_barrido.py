"""Compara las salidas de barrido_ga_crash.py sin el fix y con el fix.

Uso:  python comparar_barrido.py <salida_sin_fix.txt> <salida_con_fix.txt>
"""
import ast, sys


def cargar(p):
    d = {}
    for linea in open(p):
        linea = linea.strip()
        if linea.startswith('('):
            t = ast.literal_eval(linea)
            d[t[:3]] = t[3:]
    return d


a, b = cargar(sys.argv[1]), cargar(sys.argv[2])
ok = [k for k, v in a.items() if v[0] == 'ok']
cr = [k for k, v in a.items() if v[0] == 'CRASH']
print(f'sin fix: {len(ok)} ok, {len(cr)} crash (de {len(a)}) | con fix: {sum(v[0] == "ok" for v in b.values())} ok (de {len(b)})')
print(f'las que funcionaban sin el fix, identicas con el fix: {sum(a[k] == b[k] for k in ok)}/{len(ok)}')
print(f'las que se caian sin el fix, ahora terminan: {sum(b[k][0] == "ok" for k in cr)}/{len(cr)}')
