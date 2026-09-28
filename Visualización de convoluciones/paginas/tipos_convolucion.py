import time

import numpy as np
import streamlit as st
from matplotlib.figure import Figure
from scipy import signal

from core import animaciones as an
from core import convolution as conv
from core import kernels, plots_teoria, samples
from core.ui import gif_2d, parsear_lista

st.title("📚 Origen y tipos de convolución")

tab_origen, tab_lineal, tab_circ, tab_cnn, tab_prop = st.tabs(
    ["¿De dónde surge?", "Lineal: completa · misma · válida", "Circular",
     "Redes neuronales: paso · relleno · dilatación", "Propiedades"])

# ===========================================================================
# ¿De dónde surge?
# ===========================================================================
with tab_origen:
    st.header("La convolución surge de los sistemas lineales e invariantes (LTI)")
    st.markdown(
        r"""
Imagina un sistema (una sala, un filtro electrónico, la lente de una cámara) que cumple dos
propiedades:

1. **Linealidad**: si la entrada se escala o se suma, la salida también:
   $T\{a\,x_1 + b\,x_2\} = a\,T\{x_1\} + b\,T\{x_2\}$.
2. **Invariancia en el tiempo**: si la entrada se retrasa, la salida se retrasa lo mismo.

Llamamos $h[n]$ a la **respuesta al impulso**: lo que sale cuando entra un impulso $\delta[n]$
(un aplauso en la sala, un punto de luz en la cámara). Ahora bien, **cualquier señal es una suma
de impulsos escalados y desplazados**:
"""
    )
    st.latex(r"x[n] = \sum_k x[k]\,\delta[n-k]")
    st.markdown("Por invariancia, cada $\\delta[n-k]$ produce $h[n-k]$; por linealidad, "
                "$x[k]\\,\\delta[n-k]$ produce $x[k]\\,h[n-k]$ y la salida total es la suma:")
    st.latex(r"y[n] = \sum_k x[k]\,h[n-k] = (x * h)[n]"
             r"\qquad\text{(en tiempo continuo: } y(t) = \int x(\tau)\,h(t-\tau)\,d\tau\text{)}")
    st.success("**Conclusión:** un sistema LTI queda descrito por completo por su respuesta al "
               "impulso h, y su salida es *siempre* la convolución de la entrada con h. El volteo "
               "h[n − k] no es un capricho: aparece porque la muestra que entró hace k instantes "
               "ya lleva n − k instantes \"sonando\".")

    st.subheader("Visualízalo: la salida es una suma de copias de h")
    c1, c2 = st.columns(2)
    xs = parsear_lista(c1.text_input("x[n]", "1, 0, 0.5, -1", key="sup_x"))
    hs = parsear_lista(c2.text_input("h[n]", "1, 0.7, 0.4, 0.1", key="sup_h"))
    if len(xs) and len(hs):
        st.pyplot(plots_teoria.superposicion_1d(xs, hs))

    st.subheader("En 2D: cada píxel es un impulso")
    st.markdown("En una imagen, cada píxel es un punto de luz. Un sistema óptico convierte cada "
                "punto en una mancha con la forma de su **PSF** (*point spread function*, la "
                "respuesta al impulso 2D). La imagen borrosa es la suma de todas esas manchas.")
    puntos = np.zeros((40, 40))
    puntos[8, 10], puntos[20, 28], puntos[30, 12] = 1, 0.6, 0.8
    psf = np.zeros((9, 9))
    psf[:, 1] = 1
    psf[7, 1:8] = 1
    psf += 0.3 * kernels.gaussiano_2d(9, 2) / kernels.gaussiano_2d(9, 2).max()
    fig = Figure(figsize=(9, 3))
    axs = fig.subplots(1, 3)
    for ax, img, titulo in [(axs[0], puntos, "Entrada: 3 impulsos"),
                            (axs[1], psf, "PSF h (en forma de L)"),
                            (axs[2], conv.aplicar_2d(puntos, psf), "Salida x * h")]:
        ax.imshow(img, cmap="magma")
        ax.set_title(titulo, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig)

    st.header("¿Y la correlación de dónde surge?")
    st.markdown(
        r"""
La correlación nace de otra pregunta: **¿qué tanto se parece la señal a un patrón h en cada
posición?** Para medir parecido se usa el **producto punto**, $\sum_n x[n+l]\,h[n]$, que es
máximo cuando las dos señales "se alinean" (desigualdad de Cauchy-Schwarz). Por eso el kernel
**no** se voltea: se compara el patrón tal como es.

Así funcionan el **filtro adaptado** (*matched filter*) del radar y el sonar, la sincronización
del GPS, la búsqueda de un patrón en una imagen (*template matching*) o la estimación del
retardo entre dos micrófonos. De hecho, correlacionar con h es lo mismo que convolucionar con
h volteado: $x \star h = x * h[-n]$.
"""
    )
    c1, c2 = st.columns([1, 3])
    ruido = c1.slider("Nivel de ruido", 0.0, 3.0, 1.0, 0.1, key="corr_ruido")
    semilla = c1.number_input("Semilla (cambia la posición)", 0, 999, 7, key="corr_semilla")
    rng = np.random.default_rng(int(semilla))
    t = np.arange(80)
    plantilla = np.sin(2 * np.pi * t * (0.02 + 0.15 * t / 80)) * np.hanning(80)
    posicion = int(rng.integers(50, 850))
    senal = ruido * rng.standard_normal(1000)
    senal[posicion:posicion + 80] += plantilla * 2
    with c2:
        st.pyplot(plots_teoria.deteccion_por_correlacion(senal, plantilla, posicion))
    c1.caption("Aun cuando a simple vista la plantilla desaparece en el ruido, la correlación "
               "suele encontrarla. Sube el ruido para ver cuándo falla.")

# ===========================================================================
# Lineal
# ===========================================================================
with tab_lineal:
    st.header("Convolución lineal: tres tamaños de salida")
    st.markdown(
        r"""
Con una señal de $N$ muestras y un kernel de $M$, el kernel puede solaparse con la señal de
varias maneras. Según qué posiciones se conserven hay tres "modos" (así se llaman en NumPy,
SciPy y MATLAB):

| Modo | Longitud (1D) | Tamaño (2D, imagen H×W, kernel K×K) | ¿Qué conserva? |
|---|---|---|---|
| **Completa** (`full`) | $N + M - 1$ | $(H+K-1)\times(W+K-1)$ | Todo solapamiento, aunque sea de una sola muestra |
| **Misma** (`same`) | $N$ | $H \times W$ | La parte central, del mismo tamaño que la entrada |
| **Válida** (`valid`) | $N - M + 1$ | $(H-K+1)\times(W-K+1)$ | Sólo donde el kernel cabe completo (sin relleno) |

En *completa* y *misma* hay que inventar valores fuera de la señal: eso es el **tratamiento del
borde** (ceros, espejo, periódico) que eliges en el laboratorio de imágenes.
"""
    )
    c1, c2 = st.columns(2)
    xl = parsear_lista(c1.text_input("x[n]", "1, 2, 3, 4, 5, 4, 3, 2", key="lin_x"))
    hl = parsear_lista(c2.text_input("h[n]", "1, 1, 1", key="lin_h"))
    if len(xl) >= len(hl) > 0:
        st.pyplot(plots_teoria.modos_lineales(xl, hl))
    else:
        st.warning("Para el modo válido se necesita N ≥ M.")

# ===========================================================================
# Circular
# ===========================================================================
with tab_circ:
    st.header("Convolución circular")
    st.latex(r"y[n] = (x \circledast_L h)[n] = \sum_{k=0}^{L-1} x[k]\; h[(n-k) \bmod L]")
    st.markdown(
        r"""
**¿De dónde surge?** De la **transformada discreta de Fourier (DFT/FFT)**. La DFT de $L$
puntos supone que la señal se **repite periódicamente** cada $L$ muestras, y su propiedad de
convolución dice que:

$$\text{IDFT}\{X[k]\cdot H[k]\} = x \circledast_L h \qquad\text{(circular, ¡no lineal!)}$$

Lo que "se sale" por la derecha **reaparece por la izquierda** y se suma al inicio: es el
**aliasing temporal**. Por eso, para filtrar con la FFT (que es mucho más rápido que la suma
directa), se rellena con ceros hasta $L \ge N + M - 1$: así la circular coincide con la lineal.
Esa es la base de `scipy.signal.fftconvolve` y del *overlap-add* que usamos en tiempo real.

En 2D pasa lo mismo: el borde **Periódico** del laboratorio de imágenes es una convolución
circular, y por eso ahí $|Y| = |X|\cdot|H|$ se cumple **exactamente**.
"""
    )
    c1, c2 = st.columns(2)
    xc = parsear_lista(c1.text_input("x[n]", "1, 2, 3, 4", key="circ_x",
                                     help="Prueba a añadir ceros al final: eso es el *zero padding*."))
    hc = parsear_lista(c2.text_input("h[n]", "1, 1, 1", key="circ_h"))
    if len(xc) and len(hc):
        n_lin = len(xc) + len(hc) - 1
        L = st.slider("Longitud de la DFT, L", max(len(xc), len(hc)), n_lin + 4, max(len(xc), len(hc)),
                      key="circ_L", help=f"Con L ≥ N + M − 1 = {n_lin} no hay aliasing.")
        st.pyplot(plots_teoria.circular_vs_lineal(xc, hc, L))
        c1, c2 = st.columns(2)
        c1.code("lineal   = [" + ", ".join(f"{v:g}" for v in np.convolve(xc, hc)) + "]")
        c2.code(f"circular (L={L}) = [" + ", ".join(f"{v:g}" for v in np.round(conv.circular_1d(xc, hc, L), 6)) + "]")

# ===========================================================================
# Redes neuronales
# ===========================================================================
with tab_cnn:
    st.header("Paso, relleno y dilatación (redes neuronales convolucionales)")
    st.markdown(
        r"""
Las capas convolucionales de las CNN generalizan la convolución 2D con tres parámetros:

* **Relleno** $p$ (*padding*): ceros añadidos alrededor. Con $p = (k-1)/2$ la salida mide lo
  mismo que la entrada (modo *misma*); con $p = 0$ es el modo *válida*.
* **Paso** $s$ (*stride*): cuántos píxeles salta el kernel entre posiciones. Con $s = 2$ la
  salida mide la mitad: **reduce la resolución** (como un submuestreo).
* **Dilatación** $d$: separa los coeficientes del kernel, dejando huecos. Un kernel de 3×3 con
  $d = 2$ "ve" una zona de 5×5 con el mismo número de pesos (**campo receptivo** más grande).

$$o = \left\lfloor \frac{i + 2p - d\,(k-1) - 1}{s} \right\rfloor + 1$$

Como en *deep learning*, la animación usa **correlación** por defecto (los pesos no se voltean).
"""
    )
    imagenes = dict(an.IMAGENES_PEQUENAS)
    imagenes["Números 1–49 (7×7)"] = np.arange(1, 50, dtype=float).reshape(7, 7)
    c1, c2, c3 = st.columns(3)
    nombre_img = c1.selectbox("Imagen", list(imagenes), index=len(imagenes) - 1, key="cnn_img")
    nombre_k = c2.selectbox("Kernel", list(an.KERNELS_PEQUENOS), key="cnn_k")
    operacion = c3.radio("Operación", conv.OPERACIONES, index=1, key="cnn_op")
    c1, c2, c3 = st.columns(3)
    paso = c1.slider("Paso s", 1, 3, 2, key="cnn_s")
    relleno = c2.slider("Relleno p", 0, 2, 0, key="cnn_p")
    dilatacion = c3.slider("Dilatación d", 1, 3, 1, key="cnn_d")

    x_img, k_img = imagenes[nombre_img], an.KERNELS_PEQUENOS[nombre_k]
    kh = k_img.shape[0]
    tam_efectivo = dilatacion * (kh - 1) + 1
    if tam_efectivo > x_img.shape[0] + 2 * relleno:
        st.warning("El kernel (con la dilatación) no cabe en la imagen: aumenta el relleno o "
                   "reduce la dilatación.")
    else:
        y_cnn = conv.convolucion_2d_cnn(x_img, k_img, operacion, paso, relleno, dilatacion)
        i = x_img.shape[0]
        st.markdown(f"Tamaño de salida: $\\lfloor ({i} + 2\\cdot{relleno} - {dilatacion}\\cdot"
                    f"({kh}-1) - 1) / {paso} \\rfloor + 1 = $ **{y_cnn.shape[0]}** "
                    f"(filas) × **{y_cnn.shape[1]}** (columnas)")
        n_cuadros = y_cnn.size
        if st.button(f"🎞️ Generar animación ({n_cuadros} cuadros)", key="cnn_gif_btn"):
            st.session_state.cnn_gif = gif_2d(x_img, k_img, operacion, paso, relleno, dilatacion, 700)
        if st.session_state.get("cnn_gif"):
            st.image(st.session_state.cnn_gif)
            st.download_button("⬇️ Descargar GIF", st.session_state.cnn_gif, "cnn.gif", "image/gif")

# ===========================================================================
# Propiedades
# ===========================================================================
with tab_prop:
    st.header("Propiedades útiles de la convolución")
    st.markdown(
        r"""
| Propiedad | Fórmula | ¿Para qué sirve? |
|---|---|---|
| Conmutativa | $x * h = h * x$ | Da igual cuál se desliza: señal y kernel son intercambiables |
| Asociativa | $(x * h_1) * h_2 = x * (h_1 * h_2)$ | Varios filtros en **cascada** equivalen a uno solo |
| Distributiva | $x * (h_1 + h_2) = x * h_1 + x * h_2$ | Filtros en **paralelo** se suman (p. ej. *sharpen* = identidad + detalle) |
| Elemento neutro | $x * \delta = x$ | El kernel identidad |
| Desplazamiento | $x * \delta[n-d] = x[n-d]$ | Un impulso desplazado retrasa la señal (base del eco) |
| Teorema de convolución | $\mathcal{F}\{x*h\} = X\cdot H$ | Filtrar = multiplicar espectros; cálculo rápido con FFT |
"""
    )

    st.subheader("Asociativa: dos desenfoques gaussianos = uno más grande")
    st.markdown(r"Convolucionar dos gaussianas de desviaciones $\sigma_1$ y $\sigma_2$ da otra "
                r"gaussiana con $\sigma = \sqrt{\sigma_1^2 + \sigma_2^2}$.")
    c1, c2 = st.columns([1, 3])
    s1 = c1.slider("σ₁", 0.5, 5.0, 2.0, 0.5, key="prop_s1")
    s2 = c1.slider("σ₂", 0.5, 5.0, 3.0, 0.5, key="prop_s2")
    n = np.arange(-25, 26)
    g = lambda s: np.exp(-n**2 / (2 * s**2)) / np.exp(-n**2 / (2 * s**2)).sum()
    cascada = np.convolve(g(s1), g(s2), mode="same")
    fig = Figure(figsize=(8, 2.8))
    ax = fig.subplots()
    ax.plot(n, g(s1), label=f"h₁ (σ = {s1})")
    ax.plot(n, g(s2), label=f"h₂ (σ = {s2})")
    ax.plot(n, cascada, "k", linewidth=3, alpha=0.4, label="h₁ * h₂")
    ax.plot(n, g(np.hypot(s1, s2)), "r--", label=f"gaussiana σ = {np.hypot(s1, s2):.2f}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    c2.pyplot(fig)

    st.subheader("Separabilidad: un kernel 2D como dos kernels 1D")
    st.markdown(
        r"""
Si el kernel es el producto de una columna por una fila, $h = u\,v^T$ (matriz de **rango 1**),
entonces convolucionar con $h$ equivale a convolucionar con $u$ en vertical y luego con $v$ en
horizontal. Con un kernel de $K\times K$ el costo por píxel pasa de $K^2$ a $2K$ operaciones.
Ejemplos: el promedio, el gaussiano y Sobel ($[1,2,1]^T\,[-1,0,1]$). El laplaciano **no** es
separable.
"""
    )
    filas = []
    for nombre in kernels.KERNELS_2D:
        if nombre.startswith("Personalizado"):
            continue
        k = kernels.kernel_2d(nombre, 5)
        filas.append({"Kernel (5×5)": nombre, "Rango": int(np.linalg.matrix_rank(k, tol=1e-10)),
                      "¿Separable?": "✅ sí" if np.linalg.matrix_rank(k, tol=1e-10) == 1 else "❌ no"})
    c1, c2 = st.columns([2, 3])
    c1.dataframe(filas, hide_index=True)

    with c2:
        tam = st.select_slider("Tamaño del gaussiano", [5, 9, 15, 21, 31], 15, key="prop_tam")
        img = samples.preparar_imagen(samples.cargar_imagen("Camarógrafo (camera)"), True, 512)
        k2 = kernels.gaussiano_2d(tam)
        u, sv, vt = np.linalg.svd(k2)
        col, fila = u[:, 0] * np.sqrt(sv[0]), vt[0] * np.sqrt(sv[0])
        t0 = time.perf_counter()
        directo = signal.convolve2d(img, k2, mode="same")
        t1 = time.perf_counter()
        separado = signal.convolve2d(signal.convolve2d(img, col[:, None], mode="same"),
                                     fila[None, :], mode="same")
        t2 = time.perf_counter()
        st.metric("Convolución 2D directa", f"{(t1 - t0) * 1000:.1f} ms",
                  help=f"{tam}² = {tam * tam} multiplicaciones por píxel")
        st.metric("Dos convoluciones 1D", f"{(t2 - t1) * 1000:.1f} ms",
                  delta=f"{(t1 - t0) / max(t2 - t1, 1e-9):.1f}× más rápido", delta_color="normal",
                  help=f"2·{tam} = {2 * tam} multiplicaciones por píxel")
        st.caption(f"Diferencia máxima entre ambos resultados: {np.abs(directo - separado).max():.1e}")
