import inspect

import numpy as np
import streamlit as st
from PIL import Image

from core import convolution as conv
from core import plots, samples
from core.ui import editor_kernel_2d

st.title("🖼️ Convolución en imágenes")


@st.cache_data
def _imagen_precargada(nombre: str) -> np.ndarray:
    return samples.cargar_imagen(nombre)


def _ampliar(img: np.ndarray, minimo: int = 256) -> np.ndarray:
    """Amplía imágenes pequeñas (vecino más cercano) para ver los píxeles."""
    factor = max(1, minimo // max(img.shape[:2]))
    if factor == 1:
        return img
    return np.repeat(np.repeat(img, factor, axis=0), factor, axis=1)


# ---------------------------------------------------------------------------
# 1. Imagen de entrada (barra lateral)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Imagen de entrada")
    fuente = st.radio("Fuente", ["Precargada (scikit-image)", "Sintética", "Subir archivo"])
    if fuente == "Precargada (scikit-image)":
        nombre = st.selectbox("Imagen", list(samples.IMAGENES_SKIMAGE))
        original = _imagen_precargada(nombre)
    elif fuente == "Sintética":
        nombre = st.selectbox("Imagen", list(samples.IMAGENES_SINTETICAS))
        original = _imagen_precargada(nombre)
    else:
        archivo = st.file_uploader("Imagen", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        if archivo is None:
            st.info("Sube una imagen para continuar.")
            st.stop()
        original = np.array(Image.open(archivo))

    gris = st.checkbox("Convertir a escala de grises", value=True)
    lado_max = st.slider("Tamaño máximo (px)", 64, 1024, 512, step=64,
                         help="Las imágenes grandes se reducen para que el cálculo sea rápido.")
    imagen = samples.preparar_imagen(original, gris, lado_max)
    st.caption(f"Tamaño de trabajo: {imagen.shape[1]}×{imagen.shape[0]} px"
               + ("" if imagen.ndim == 2 else f" · {imagen.shape[2]} canales"))

# ---------------------------------------------------------------------------
# 2. Kernel y opciones
# ---------------------------------------------------------------------------
col_kernel, col_vista = st.columns([3, 2])
with col_kernel:
    st.subheader("2. Diseña el kernel")
    kernel = editor_kernel_2d("img")
with col_vista:
    st.subheader("Vista del kernel")
    tab_mapa, tab_3d, tab_freq = st.tabs(["Mapa de calor", "Superficie 3D", "Frecuencia |H|"])
    with tab_mapa:
        st.pyplot(plots.matriz_anotada(kernel, "Kernel h"), width="content")
    with tab_3d:
        st.pyplot(plots.superficie_kernel(kernel), width="content")
    with tab_freq:
        st.pyplot(plots.respuesta_frecuencia_2d(kernel), width="content")
        st.caption("Centro = frecuencias bajas (zonas lisas); orillas = frecuencias altas "
                   "(bordes y detalles finos).")

st.subheader("3. Operación")
c1, c2, c3 = st.columns(3)
operacion = c1.radio("Operación", conv.OPERACIONES, horizontal=True)
borde = c2.radio("Tipo de relleno (borde)", list(conv.BORDES), horizontal=True,
                 help="Con qué valores se rellena alrededor de la imagen: ceros (*zero padding*), "
                      "un reflejo de la imagen o la imagen repetida periódicamente.")
visual = c3.radio("Visualización del resultado", conv.METODOS_VISUALIZACION,
                  help="Los filtros de bordes dan valores negativos: elige cómo mostrarlos.")

# --- Relleno (padding) y paso (stride) --------------------------------------
k_tam = kernel.shape[0]
p_misma = k_tam // 2
c1, c2, c3 = st.columns(3)
modo_relleno = c1.radio(
    "Relleno (padding)", ["'Misma' automático", "Sin relleno ('válida')", "Manual"],
    key="img_modo_relleno",
    help=f"'Misma': p = (k − 1)/2 = {p_misma}, la salida mide lo mismo que la entrada (si s = 1). "
         "'Válida': p = 0, el kernel sólo se coloca donde cabe completo.")
if modo_relleno == "Manual":
    relleno = c2.number_input("p (píxeles por lado)", 0, 64, p_misma, key="img_p")
else:
    relleno = p_misma if modo_relleno.startswith("'Misma'") else 0
    c2.metric("p (píxeles por lado)", relleno)
paso = c3.number_input("Paso s (stride)", 1, 16, 1, key="img_s",
                       help="Cada cuántos píxeles se coloca el kernel. s = 2 reduce la salida a la mitad.")

alto_in, ancho_in = imagen.shape[:2]
alto_out = conv.tamano_salida(alto_in, k_tam, relleno, paso)
ancho_out = conv.tamano_salida(ancho_in, k_tam, relleno, paso)

st.markdown("**Dimensión de la salida** (i = tamaño de entrada, k = kernel, p = relleno, s = paso):")
st.latex(r"o = \left\lfloor \frac{i + 2p - k}{s} \right\rfloor + 1")
st.latex(
    rf"\text{{alto}} = \left\lfloor \frac{{{alto_in} + 2\cdot{relleno} - {k_tam}}}{{{paso}}} \right\rfloor + 1 = \mathbf{{{alto_out}}}"
    rf"\qquad \text{{ancho}} = \left\lfloor \frac{{{ancho_in} + 2\cdot{relleno} - {k_tam}}}{{{paso}}} \right\rfloor + 1 = \mathbf{{{ancho_out}}}"
)
if alto_out < 1 or ancho_out < 1:
    st.error("El kernel no cabe en la imagen rellenada: aumenta el relleno, reduce el kernel "
             "o usa una imagen más grande.")
    st.stop()
if relleno > max(alto_in, ancho_in) and borde != "Ceros":
    st.warning("El relleno es mayor que la imagen: el espejo/periódico se repite varias veces.")

# ---------------------------------------------------------------------------
# 4. Resultado
# ---------------------------------------------------------------------------
resultado = conv.aplicar_2d_relleno_paso(imagen, kernel, operacion, borde, (relleno, relleno), paso)
misma_dimension = relleno == p_misma and paso == 1

st.subheader("4. Resultado")
ver_relleno = st.checkbox("Mostrar la entrada con el relleno", value=relleno > 0 and relleno != p_misma,
                          disabled=relleno == 0, key="img_ver_relleno")
entrada_vista = imagen
if ver_relleno and relleno > 0:
    pads = [(relleno, relleno)] * 2 + [(0, 0)] * (imagen.ndim - 2)
    entrada_vista = np.pad(imagen, pads, mode=conv.BORDES[borde][1])
c1, c2 = st.columns(2)
c1.image(_ampliar(entrada_vista),
         caption=f"Entrada x · {entrada_vista.shape[0]}×{entrada_vista.shape[1]} px"
                 + (" (con relleno)" if entrada_vista is not imagen else ""),
         clamp=True, width="stretch")
c2.image(_ampliar(conv.para_mostrar(resultado, visual)),
         caption=f"Salida y = x {'*' if operacion == 'Convolución' else '⋆'} h · "
                 f"{resultado.shape[0]}×{resultado.shape[1]} px",
         clamp=True, width="stretch")
st.caption(f"Rango de la salida: mínimo {resultado.min():.3f}, máximo {resultado.max():.3f}. "
           "Las imágenes se muestran al mismo ancho; compara los tamaños en píxeles de los pies de foto.")

# ---------------------------------------------------------------------------
# 5. Dominio de la frecuencia
# ---------------------------------------------------------------------------
st.subheader("5. Dominio de la frecuencia: transformada de Fourier 2D")
st.markdown(
    r"**Teorema de convolución:** convolucionar en el espacio equivale a multiplicar en "
    r"frecuencia, $\;Y(f_x, f_y) = X(f_x, f_y)\cdot H(f_x, f_y)$. Compara el panel de "
    r"*predicción* $|X|\cdot|H|$ con la FFT real del resultado $|Y|$."
)


def _luminancia(img: np.ndarray) -> np.ndarray:
    # Combinación lineal de canales: conmuta con la convolución.
    return img if img.ndim == 2 else img[..., :3] @ np.array([0.2125, 0.7154, 0.0721])


if not misma_dimension:
    st.info(f"Para comparar X·H con Y ambas deben tener el mismo tamaño, así que aquí se usa la "
            f"salida 'misma' (p = {p_misma}, s = 1). Un paso s > 1 submuestrea la salida y "
            "*repliega* su espectro (aliasing).")
resultado_misma = resultado if misma_dimension else conv.aplicar_2d(imagen, kernel, operacion, borde)
st.pyplot(plots.espectros_2d(_luminancia(imagen), kernel, _luminancia(resultado_misma)))
st.caption(
    "Los espectros están centrados (fftshift): el centro es la componente de frecuencia 0 "
    "(brillo promedio) y hacia afuera crecen las frecuencias. Se usa escala logarítmica "
    "porque el centro es miles de veces más intenso que el resto. "
    + ("En imágenes a color se muestra la luminancia. " if imagen.ndim == 3 else "")
    + ("Con borde **Periódico** la igualdad Y = X·H es exacta (convolución circular); "
       "con otros bordes aparecen diferencias por los efectos de borde, sobre todo con "
       "filtros de bordes (Sobel, Laplaciano), que detectan el salto en la orilla de la imagen."
       if borde != "Periódico" else
       "Con borde **Periódico** la igualdad es exacta: la FFT supone que la imagen se repite.")
)

# ---------------------------------------------------------------------------
# 6. Paso a paso: cálculo de un píxel
# ---------------------------------------------------------------------------
st.subheader("6. Paso a paso: ¿cómo se calcula un píxel?")
if imagen.ndim == 3:
    canal = st.radio("Canal", ["R", "G", "B"], horizontal=True)
    plano = imagen[..., "RGB".index(canal)]
else:
    plano = imagen

def _indice(columna, etiqueta: str, n: int) -> int:
    # Un slider necesita mínimo < máximo; si la salida mide 1 sólo hay un índice posible.
    if n == 1:
        columna.markdown(f"{etiqueta}: **0** (la salida mide 1)")
        return 0
    return columna.slider(etiqueta, 0, n - 1, n // 2)


c1, c2 = st.columns(2)
fila = _indice(c1, "Fila de la salida (i)", alto_out)
col = _indice(c2, "Columna de la salida (j)", ancho_out)

d = conv.detalle_pixel(plano, kernel, fila, col, operacion, borde, (relleno, relleno), paso)
texto_kernel = "Kernel volteado 180°" if operacion == "Convolución" else "Kernel (sin voltear)"
f0, c0 = fila * paso - relleno, col * paso - relleno  # esquina de la ventana en la imagen original
st.caption(f"La ventana de y[{fila}, {col}] empieza en la posición (i·s, j·s) = ({fila * paso}, "
           f"{col * paso}) de la imagen rellenada, es decir, en ({f0}, {c0}) de la imagen original"
           + (" (los índices negativos o fuera de rango son relleno)." if min(f0, c0) < 0
              or f0 + k_tam > alto_in or c0 + k_tam > ancho_in else "."))

c1, c2, c3 = st.columns(3)
c1.pyplot(plots.matriz_anotada(d["vecindad"], f"Vecindad (filas {f0}…{f0 + k_tam - 1})",
                               cmap="gray", simetrica=False), width="content")
c2.pyplot(plots.matriz_anotada(d["kernel"], texto_kernel), width="content")
c3.pyplot(plots.matriz_anotada(d["producto"], "Producto elemento a elemento"),
          width="content")

st.success(f"**y[{fila}, {col}] = Σ (vecindad × kernel) = {d['suma']:.4f}**  "
           f"(valor en la salida: {(resultado if resultado.ndim == 2 else resultado[..., 'RGB'.index(canal)])[fila, col]:.4f})")
if operacion == "Convolución":
    st.caption("En la convolución el kernel se voltea antes de multiplicar. "
               "Cambia a *Correlación* para ver la diferencia con un kernel no simétrico.")

with st.expander("🧮 Ver la implementación manual y compararla con SciPy"):
    st.code(inspect.getsource(conv.aplicar_2d_manual), language="python")
    manual = conv.aplicar_2d_manual(plano, kernel, operacion, borde)
    rapido = conv.aplicar_2d(plano, kernel, operacion, borde)
    st.write(f"Error máximo entre la versión manual y `scipy.signal`: "
             f"`{np.abs(manual - rapido).max():.2e}`")
