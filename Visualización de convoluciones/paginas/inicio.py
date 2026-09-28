import numpy as np
import streamlit as st

from core import animaciones as an
from core import convolution as conv
from core.ui import gif_fijo

st.title("🌀 Visualizador de convolución y correlación")
st.markdown(
    """
Esta aplicación sirve para **experimentar** con la convolución y la correlación, dos de las
operaciones fundamentales del procesamiento de señales, audio e imágenes. Tú diseñas el
**kernel** (también llamado *filtro*, *máscara* o *respuesta al impulso*), eliges una señal
y observas el resultado.
"""
)

# ===========================================================================
st.header("1. Convolución vs. correlación")
# ===========================================================================
st.markdown("Las dos operaciones **deslizan** un kernel sobre la señal, **multiplican** "
            "elemento a elemento y **suman**. La única diferencia es que la convolución "
            "**voltea** el kernel antes de deslizarlo.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Convolución  ( * )")
    st.latex(r"y[n] = (x * h)[n] = \sum_{k} x[k]\, h[n-k]")
    st.latex(r"y[i,j] = \sum_{m}\sum_{n} x[i-m,\, j-n]\; h[m,n]")
with c2:
    st.subheader("Correlación  ( ⋆ )")
    st.latex(r"r[n] = (x \star h)[n] = \sum_{k} x[k+n]\, h[k]")
    st.latex(r"r[i,j] = \sum_{m}\sum_{n} x[i+m,\, j+n]\; h[m,n]")

st.markdown(
    r"""
| | **Convolución** | **Correlación** |
|---|---|---|
| Kernel | Se **voltea** (1D) o se **gira 180°** (2D) | Se usa **tal cual** |
| ¿Qué calcula? | La **salida de un sistema** lineal e invariante (filtro) | El **parecido** entre la señal y el kernel en cada posición |
| Conmutativa | Sí: $x * h = h * x$ | No: $x \star h$ es $h \star x$ al revés |
| Asociativa | Sí: $(x * h_1) * h_2 = x * (h_1 * h_2)$ → filtros en cascada | No |
| En frecuencia | $Y = X \cdot H$ | $R = X \cdot H^{*}$ (conjugado) |
| Con el impulso $\delta$ | $\delta * h = h$ (aparece el kernel) | $\delta \star h$ = $h$ volteado |
| Usos típicos | Filtrado, desenfoque, eco, reverberación, sistemas físicos | Detección de patrones, medir retardos, radar, GPS, *template matching* |
| Kernel simétrico | Dan **exactamente lo mismo** | Dan **exactamente lo mismo** |
"""
)
st.info("💡 En *deep learning* (PyTorch, TensorFlow) las capas llamadas \"convolución\" en "
        "realidad calculan una **correlación**: como los pesos se aprenden, da igual si están "
        "volteados o no.")

# ---------------------------------------------------------------------------
st.subheader("En 1D: el kernel se voltea")
x1, h1 = an.X_INICIO_1D, an.H_INICIO_1D
st.markdown(f"Ejemplo con $x = {list(x1)}$ y $h = {list(h1)}$ (un kernel **no simétrico**). "
            "En la convolución el kernel aparece como $[0.25,\\ 0.5,\\ 1]$ al deslizarse; "
            "en la correlación, como $[1,\\ 0.5,\\ 0.25]$.")
c1, c2 = st.columns(2)
c1.image(gif_fijo("convolucion_1d"), caption="Convolución 1D", width="stretch")
c2.image(gif_fijo("correlacion_1d"), caption="Correlación 1D", width="stretch")
fmt = lambda v: "[" + ", ".join(f"{a:g}" for a in v) + "]"
c1.code(f"x * h = {fmt(conv.aplicar_1d(x1, h1, 'Convolución'))}")
c2.code(f"x ⋆ h = {fmt(conv.aplicar_1d(x1, h1, 'Correlación'))}")

# ---------------------------------------------------------------------------
st.subheader("En 2D: el kernel se gira 180°")
st.markdown(r"En 2D, voltear significa invertir **los dos ejes**: $h[m,n] \rightarrow h[-m,-n]$. "
            "Eso equivale a voltearlo horizontalmente y luego verticalmente, o a **girarlo 180°**. "
            "¡No es una transposición!")
c1, c2 = st.columns([3, 1])
c1.pyplot(an.figura_volteo(an.H_INICIO_2D))
c2.image(gif_fijo("rotacion_kernel"), caption="Giro de 180°", width="stretch")

st.markdown("Ahora el kernel se desliza sobre una imagen de 5×5 (con relleno de ceros). "
            "Observa que en la convolución los números del kernel aparecen en orden inverso.")
c1, c2 = st.columns(2)
c1.image(gif_fijo("convolucion_2d"), caption="Convolución 2D (primero gira el kernel)",
         width="stretch")
c2.image(gif_fijo("correlacion_2d"), caption="Correlación 2D (kernel sin girar)", width="stretch")

st.subheader("¿Cuándo dan lo mismo?")
st.markdown(
    r"""
Si el kernel es **simétrico respecto a su centro** ($h[m,n] = h[-m,-n]$), girarlo no cambia
nada y ambas operaciones coinciden: promedio, gaussiano, laplaciano... Con kernels **no
simétricos** (Sobel, relieve, desenfoque de movimiento, un eco) el resultado cambia:
por ejemplo, Sobel X con convolución resalta los bordes con el **signo opuesto** que con correlación.
"""
)

# ===========================================================================
st.header("2. Mapa de la aplicación")
# ===========================================================================
st.markdown(
    """
**Teoría**
* **Origen y tipos de convolución**: de dónde surge (sistemas LTI), para qué sirve la
  correlación, convolución lineal (completa / misma / válida), **circular** y las variantes
  de las redes neuronales (paso, relleno, dilatación).
* **Filtros FIR y simetría**: los tipos I–IV de fase lineal, el efecto de un filtro simétrico
  y la simetría en 2D.
* **Animaciones**: genera GIFs de la convolución y la correlación con tus propios datos.

**Laboratorios**
* **Imágenes**: diseña un kernel 2D, aplícalo y míralo en el dominio de la frecuencia.
* **Audio**: filtros, ecos y reverberación; laboratorio paso a paso en 1D.
* **Tiempo real**: la cámara y el micrófono filtrados en vivo.
"""
)
