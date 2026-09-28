"""Componentes de interfaz reutilizables entre páginas."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core import animaciones, kernels

CARPETA_GIFS = Path(__file__).resolve().parent.parent / "assets" / "gifs"


# ---------------------------------------------------------------------------
# Animaciones
# ---------------------------------------------------------------------------
def gif_fijo(nombre: str) -> bytes:
    """GIF de ``animaciones.GIFS_INICIO``: se genera una vez y se guarda en assets/gifs."""
    ruta = CARPETA_GIFS / f"{nombre}.gif"
    if not ruta.exists():
        with st.spinner(f"Generando la animación «{nombre}» (sólo la primera vez)…"):
            CARPETA_GIFS.mkdir(parents=True, exist_ok=True)
            ruta.write_bytes(animaciones.GIFS_INICIO[nombre]())
    return ruta.read_bytes()


@st.cache_data(persist="disk", show_spinner="Generando la animación…")
def gif_1d(x: np.ndarray, h: np.ndarray, operacion: str, ms: int) -> bytes:
    return animaciones.gif_1d(x, h, operacion, ms)


@st.cache_data(persist="disk", show_spinner="Generando la animación (puede tardar unos segundos)…")
def gif_2d(x: np.ndarray, k: np.ndarray, operacion: str, paso: int = 1, relleno=None,
           dilatacion: int = 1, ms: int = 450) -> bytes:
    return animaciones.gif_2d(x, k, operacion, paso, relleno, dilatacion, ms)[0]


@st.cache_data(persist="disk", show_spinner="Generando la animación…")
def gif_rotacion(k: np.ndarray) -> bytes:
    return animaciones.gif_rotacion(k)


def editor_kernel_2d(prefijo: str = "k2d") -> np.ndarray:
    """Muestra el diseñador de kernel 2D y devuelve el kernel resultante."""
    c1, c2 = st.columns([1, 2])
    with c1:
        n = st.selectbox("Tamaño", [3, 5, 7, 9, 11, 15], key=f"{prefijo}_n")
    with c2:
        nombre = st.selectbox("Kernel predefinido", list(kernels.KERNELS_2D),
                              index=2, key=f"{prefijo}_preset")
    st.caption(kernels.KERNELS_2D[nombre][1])

    base = kernels.kernel_2d(nombre, n)
    etiquetas = [str(i - n // 2) for i in range(n)]
    df = pd.DataFrame(np.round(base, 4), index=etiquetas, columns=etiquetas)

    st.markdown("**Edita los coeficientes** (doble clic en una celda):")
    # La clave depende del preset y del tamaño para reiniciar el editor al cambiarlos.
    editado = st.data_editor(
        df, key=f"{prefijo}_editor_{nombre}_{n}", width="stretch",
        column_config={c: st.column_config.NumberColumn(c, format="%.4f") for c in etiquetas},
    )
    k = editado.to_numpy(dtype=float)
    k = np.nan_to_num(k)

    c1, c2 = st.columns(2)
    with c1:
        normalizar = st.checkbox(
            "Normalizar (suma = 1)", key=f"{prefijo}_norm",
            help="Divide cada coeficiente entre la suma total. Conserva el brillo "
                 "promedio. No tiene efecto si la suma es 0 (kernels de bordes).")
    with c2:
        ganancia = st.number_input("Ganancia", value=1.0, step=0.5, key=f"{prefijo}_gain",
                                   help="Multiplica todo el kernel por este factor.")
    if normalizar and abs(k.sum()) > 1e-12:
        k = k / k.sum()
    k = k * ganancia

    st.caption(f"Suma de coeficientes: **{k.sum():.4f}**  ·  "
               f"Simétrico (180°): **{'sí' if np.allclose(k, np.flip(k)) else 'no'}**")
    return k


# ---------------------------------------------------------------------------
# Kernel 1D (audio)
# ---------------------------------------------------------------------------
PERSONALIZADO_1D = "Personalizado (escribe los coeficientes)"
ARCHIVO_1D = "Respuesta al impulso desde archivo"


def parsear_lista(texto: str) -> np.ndarray:
    """Convierte "1, 0.5; -2 3" en un arreglo. Ignora lo que no sea número."""
    valores = []
    for parte in texto.replace(";", ",").replace(" ", ",").split(","):
        try:
            valores.append(float(parte))
        except ValueError:
            pass
    return np.array(valores, dtype=float)


def editor_kernel_1d(prefijo: str, sr: int, permitir_archivo: bool = True) -> np.ndarray:
    """Muestra el diseñador de kernel 1D y devuelve h[n]."""
    opciones = list(kernels.KERNELS_1D) + [PERSONALIZADO_1D]
    if permitir_archivo:
        opciones.append(ARCHIVO_1D)
    nombre = st.selectbox("Kernel predefinido", opciones, index=5, key=f"{prefijo}_preset")

    if nombre == PERSONALIZADO_1D:
        st.caption("Escribe h[0], h[1], h[2], ... separados por comas. "
                   "Para un eco puedes intercalar muchos ceros o usar el preset *Eco*.")
        texto = st.text_input("Coeficientes", "1, 0, 0, 0, 0.5", key=f"{prefijo}_custom")
        h = parsear_lista(texto)
        if len(h) == 0:
            st.warning("No hay coeficientes válidos; se usa h = [1].")
            h = np.array([1.0])
        return h

    if nombre == ARCHIVO_1D:
        from core.audio import leer_audio
        st.caption("Sube la grabación de un aplauso o una respuesta al impulso (IR) de una "
                   "sala, iglesia, etc. Al convolucionar, tu audio sonará *como si estuviera ahí*.")
        archivo = st.file_uploader("Archivo de respuesta al impulso",
                                   type=["wav", "flac", "ogg", "mp3"], key=f"{prefijo}_ir")
        if archivo is None:
            st.info("Mientras tanto se usa h = δ[n] (identidad).")
            return np.array([1.0])
        h = leer_audio(archivo.getvalue(), sr, max_segundos=5)
        return h / (np.max(np.abs(h)) + 1e-12)

    _, descripcion, especificacion = kernels.KERNELS_1D[nombre]
    st.caption(descripcion)
    params = {}
    for p in especificacion:
        entero = float(p.paso).is_integer() and float(p.defecto).is_integer()
        tipo = int if entero else float
        params[p.nombre] = st.slider(p.etiqueta, tipo(p.minimo), tipo(p.maximo), tipo(p.defecto),
                                     tipo(p.paso), key=f"{prefijo}_{nombre}_{p.nombre}")
    return kernels.kernel_1d(nombre, sr, **params)
