"""Mide cuanta memoria usa el ObjectiveFunctionLogger (src/logging_detailed.py) por llamada a la funcion objetivo
y el pico al guardar el CSV. Sirve para estimar si un experimento cabe en la RAM de una maquina.

Uso (desde la raiz SLTH/):  python verificacion_cambios/medir_memoria_logger.py [N_llamadas=1000000]
Resultado del 2026-11-08 con 1 000 000 de llamadas y una mascara de la arquitectura R5: base 580 MB, +584 MB retenidos
(0.60 KB/llamada), pico al guardar 1308 MB (el guardado agrega ~144 MB por millon), CSV de ~126 bytes/llamada.
"""
import os, resource, sys, tempfile
sys.path.insert(0, 'src')
import torch
from logging_detailed import ObjectiveFunctionLogger


def rss_mb():
    with open('/proc/self/status') as f:
        for linea in f:
            if linea.startswith('VmRSS'):
                return int(linea.split()[1]) / 1024


N = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
mask = [(torch.rand(*s) < 0.3).float() for s in [(1024, 30), (512, 1024), (256, 512), (128, 256), (2, 128)]]
lg = ObjectiveFunctionLogger()
base = rss_mb()
for _ in range(N):
    lg.log_call(mask=mask, fitness=0.9, strategy='SS_TS', iteration=1)
despues = rss_mb()
print(f'base {base:.0f} MB | {N} llamadas: +{despues - base:.0f} MB retenidos -> {1024 * (despues - base) / N:.2f} KB/llamada')
ruta = os.path.join(tempfile.mkdtemp(), 'x.csv')
lg.save_to_csv(ruta)
pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f'pico al guardar: {pico:.0f} MB | CSV {os.path.getsize(ruta) / 1e6:.0f} MB ({os.path.getsize(ruta) / N:.0f} bytes/llamada)')
