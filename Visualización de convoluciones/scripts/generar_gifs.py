"""Genera (o regenera) los GIFs fijos de la página de inicio en assets/gifs.

Uso:
    python scripts/generar_gifs.py
"""

import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from core.animaciones import GIFS_INICIO  # noqa: E402

carpeta = RAIZ / "assets" / "gifs"
carpeta.mkdir(parents=True, exist_ok=True)
for nombre, generador in GIFS_INICIO.items():
    inicio = time.perf_counter()
    datos = generador()
    (carpeta / f"{nombre}.gif").write_bytes(datos)
    print(f"{nombre + '.gif':22s} {len(datos) / 1024:7.0f} KB  {time.perf_counter() - inicio:5.1f} s")
