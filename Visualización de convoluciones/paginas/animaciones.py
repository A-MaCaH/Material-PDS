import numpy as np
import streamlit as st

from core import animaciones as an
from core import convolution as conv
from core.ui import gif_1d, gif_2d, gif_rotacion, parsear_lista

st.title("🎞️ Animaciones")
st.markdown("Genera GIFs de la convolución y la correlación con tus propios datos. Puedes "
            "descargarlos para usarlos en tus clases o presentaciones.")

tab_1d, tab_2d, tab_rot = st.tabs(["1D", "2D", "Rotación del kernel"])


def _parsear_matriz(texto: str) -> np.ndarray | None:
    """Filas separadas por ';' y valores por comas o espacios: "1 2 3; 4 5 6"."""
    filas = [parsear_lista(f) for f in texto.split(";") if f.strip()]
    if not filas or len({len(f) for f in filas}) != 1 or len(filas[0]) == 0:
        return None
    return np.array(filas)


def _mostrar_pareja(gif_conv: bytes, gif_corr: bytes, sufijo: str):
    c1, c2 = st.columns(2)
    c1.image(gif_conv, caption="Convolución", width="stretch")
    c1.download_button("⬇️ Descargar GIF", gif_conv, f"convolucion_{sufijo}.gif", "image/gif",
                       key=f"dl_conv_{sufijo}")
    c2.image(gif_corr, caption="Correlación", width="stretch")
    c2.download_button("⬇️ Descargar GIF", gif_corr, f"correlacion_{sufijo}.gif", "image/gif",
                       key=f"dl_corr_{sufijo}")


# ===========================================================================
with tab_1d:
    c1, c2, c3 = st.columns([2, 2, 1])
    x = parsear_lista(c1.text_input("x[n]", "0, 1, 2, 3, 0", key="an1_x"))
    h = parsear_lista(c2.text_input("h[n]", "1, 0.5, 0.25", key="an1_h"))
    ms = c3.slider("ms por cuadro", 200, 2000, 700, 100, key="an1_ms")
    if len(x) == 0 or len(h) == 0:
        st.warning("Escribe al menos un número en x y en h.")
    elif len(x) + len(h) > 40:
        st.warning("Para que la animación sea legible usa señales cortas (N + M ≤ 40).")
    else:
        st.caption(f"Se generarán {len(x) + len(h) - 1} cuadros por animación.")
        if st.button("🎞️ Generar animaciones 1D", type="primary", key="an1_btn"):
            st.session_state.an1 = (gif_1d(x, h, "Convolución", ms), gif_1d(x, h, "Correlación", ms))
        if st.session_state.get("an1"):
            _mostrar_pareja(*st.session_state.an1, "1d")

# ===========================================================================
with tab_2d:
    c1, c2 = st.columns(2)
    nombre_img = c1.selectbox("Imagen", list(an.IMAGENES_PEQUENAS) + ["Personalizada"], key="an2_img")
    if nombre_img == "Personalizada":
        x2 = _parsear_matriz(c1.text_input("Imagen (filas separadas por ';')",
                                           "0 0 0 0; 0 1 1 0; 0 1 0 0; 0 0 0 0", key="an2_img_txt"))
    else:
        x2 = an.IMAGENES_PEQUENAS[nombre_img]
    nombre_k = c2.selectbox("Kernel", list(an.KERNELS_PEQUENOS) + ["Personalizado"], key="an2_k")
    if nombre_k == "Personalizado":
        k2 = _parsear_matriz(c2.text_input("Kernel (filas separadas por ';')", "1 2 0; 0 0 0; 0 0 -1",
                                           key="an2_k_txt"))
    else:
        k2 = an.KERNELS_PEQUENOS[nombre_k]

    c1, c2 = st.columns(2)
    ms2 = c1.slider("ms por cuadro", 150, 2000, 450, 50, key="an2_ms")
    relleno_same = c2.radio("Relleno", ["Misma (ceros alrededor)", "Válida (sin relleno)"],
                            horizontal=True, key="an2_relleno")

    if x2 is None or k2 is None:
        st.warning("Todas las filas deben tener el mismo número de valores.")
    elif max(x2.shape) > 8 or max(k2.shape) > 5:
        st.warning("Usa una imagen de hasta 8×8 y un kernel de hasta 5×5 para que se lea bien.")
    elif relleno_same.startswith("Válida") and (k2.shape[0] > x2.shape[0] or k2.shape[1] > x2.shape[1]):
        st.warning("Sin relleno el kernel debe caber dentro de la imagen.")
    else:
        relleno = None if relleno_same.startswith("Misma") else 0
        if np.allclose(k2, np.flip(k2)):
            st.info("Este kernel es **simétrico**: convolución y correlación darán lo mismo. "
                    "Elige uno asimétrico para ver la diferencia.")
        if st.button("🎞️ Generar animaciones 2D", type="primary", key="an2_btn"):
            st.session_state.an2 = (gif_2d(x2, k2, "Convolución", 1, relleno, 1, ms2),
                                    gif_2d(x2, k2, "Correlación", 1, relleno, 1, ms2))
        if st.session_state.get("an2"):
            _mostrar_pareja(*st.session_state.an2, "2d")

# ===========================================================================
with tab_rot:
    st.markdown("En la convolución 2D el kernel se gira 180° (equivale a voltearlo en horizontal "
                "y en vertical) antes de deslizarlo.")
    nombre_r = st.selectbox("Kernel", list(an.KERNELS_PEQUENOS), key="an_rot_k")
    k_r = an.KERNELS_PEQUENOS[nombre_r]
    c1, c2 = st.columns([3, 1])
    c1.pyplot(an.figura_volteo(k_r))
    gif_r = gif_rotacion(k_r)
    c2.image(gif_r, width="stretch")
    c2.download_button("⬇️ Descargar GIF", gif_r, "rotacion_kernel.gif", "image/gif")
    if np.allclose(k_r, np.flip(k_r)):
        st.info("Este kernel es simétrico: después de girarlo queda **igual**.")
