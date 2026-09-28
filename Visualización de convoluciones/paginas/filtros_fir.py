import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from scipy import ndimage, signal

from core import convolution as conv
from core import fir, kernels, plots_teoria, samples
from core.ui import parsear_lista

st.title("🧩 Filtros FIR y simetría")

st.markdown(
    r"""
Un filtro **FIR** (*Finite Impulse Response*) es un kernel 1D finito $h[0], \dots, h[M-1]$:
la salida es la convolución $y = x * h$. Su respuesta en frecuencia es
$H(e^{j\omega}) = \sum_n h[n]\,e^{-j\omega n}$.

Cuando los coeficientes son **simétricos** ($h[n] = h[M-1-n]$) o **antisimétricos**
($h[n] = -h[M-1-n]$), los términos se agrupan por pares y la respuesta queda como

$$H(e^{j\omega}) = A(\omega)\, e^{-j\omega\frac{M-1}{2}} \quad\text{(simétrico)}
\qquad
H(e^{j\omega}) = A(\omega)\, e^{\,j\left(\frac{\pi}{2}-\omega\frac{M-1}{2}\right)} \quad\text{(antisimétrico)}$$

con $A(\omega)$ **real**. La fase es una **recta**: *fase lineal*. Según la simetría y la
paridad de $M$ hay **cuatro tipos**:
"""
)
st.dataframe(pd.DataFrame(fir.INFO_TIPOS).T.rename_axis("Tipo"), width="stretch")

with st.expander("¿Por qué algunos tipos tienen ceros forzados?"):
    st.markdown(
        r"""
Evaluemos $H(z) = \sum_n h[n] z^{-n}$ en $z = -1$ (frecuencia $\omega = \pi$) y en $z = 1$
($\omega = 0$), agrupando cada coeficiente con su pareja simétrica $h[M-1-n]$:

* **Tipo II** (simétrico, $M$ par): $h[n](-1)^n + h[M-1-n](-1)^{M-1-n}$. Como $M-1$ es impar,
  los dos signos son opuestos y cada par se cancela: $H(-1) = 0$. El filtro **no puede dejar
  pasar la frecuencia más alta**, así que no sirve como pasa-altas.
* **Tipo III** (antisimétrico, $M$ impar): en $z = 1$ cada par es $h[n] - h[n] = 0$, y en
  $z = -1$ también se cancelan (y el coeficiente central es 0). Ceros en $\omega = 0$ y $\omega = \pi$.
* **Tipo IV** (antisimétrico, $M$ par): en $z = 1$ los pares se cancelan: $H(1) = 0$. **No deja
  pasar la componente continua**, así que no sirve como pasa-bajas; es natural para derivadores
  (la derivada de una constante es 0).
* **Tipo I**: ningún par se cancela obligatoriamente, así que sirve para cualquier filtro.
"""
    )

# ===========================================================================
st.header("Analizador de filtros FIR")
# ===========================================================================
DISENAR = "Diseñar con firwin (ventana)"
PERSONAL = "Personalizado (escribe los coeficientes)"
opcion = st.selectbox("Filtro", list(fir.EJEMPLOS) + [DISENAR, PERSONAL], key="fir_opcion")
if opcion == DISENAR:
    c1, c2, c3 = st.columns(3)
    m = c1.slider("Número de coeficientes M", 3, 101, 31, key="fir_m")
    tipo_filtro = c2.selectbox("Tipo", ["pasa-bajas", "pasa-altas"], key="fir_tipo")
    fc = c3.slider("Frecuencia de corte (ω/π)", 0.05, 0.95, 0.3, 0.05, key="fir_fc")
    if tipo_filtro == "pasa-altas" and m % 2 == 0:
        st.warning("firwin no puede diseñar un pasa-altas con M par: sería tipo II, que tiene un "
                   "cero forzado en ω = π. Se usará M + 1.")
        m += 1
    h = signal.firwin(m, fc, pass_zero=tipo_filtro == "pasa-bajas")
elif opcion == PERSONAL:
    h = parsear_lista(st.text_input("Coeficientes h[n]", "1, 2, 0, -2, -1", key="fir_custom"))
    if len(h) == 0:
        h = np.array([1.0])
else:
    h = fir.EJEMPLOS[opcion]

tipo = fir.clasificar(h)
if tipo:
    st.success(f"**Tipo {tipo}** · {fir.INFO_TIPOS[tipo]['Simetría']} · M = {len(h)} "
               f"({fir.INFO_TIPOS[tipo]['Longitud M'].lower()}) · fase lineal · retardo constante "
               f"de (M − 1)/2 = **{(len(h) - 1) / 2:g} muestras** · ceros forzados: "
               f"{fir.INFO_TIPOS[tipo]['Ceros forzados']}")
else:
    st.warning("**No simétrico**: la fase no es lineal, así que cada frecuencia se retrasa una "
               "cantidad distinta (el retardo de grupo no es constante).")

c1, c2 = st.columns([3, 1])
c1.pyplot(plots_teoria.analisis_fir(h))
with c2:
    st.pyplot(plots_teoria.plano_z(h))
    st.caption("Los ceros de un filtro de fase lineal aparecen en **pares recíprocos** "
               "(z y 1/z). Las ✕ rojas son los ceros forzados en z = ±1.")

# ===========================================================================
st.header("¿Qué efecto tiene que el filtro sea simétrico?")
# ===========================================================================
st.markdown(
    r"""
Con **fase lineal** todas las frecuencias se retrasan **lo mismo**, $(M-1)/2$ muestras: la señal
filtrada conserva su **forma** (sólo se suaviza o se afila) y llega un poco después. Si la fase
**no** es lineal, cada componente se retrasa distinto y la forma se **deforma** (dispersión de fase).

Para verlo comparamos un pasa-bajas simétrico con su versión de **fase mínima**: tienen
**exactamente la misma magnitud** $|H|$ pero distinta fase.
"""
)
c1, c2, c3 = st.columns(3)
m_cmp = c1.slider("Coeficientes", 11, 101, 41, 2, key="cmp_m")
fc_cmp = c2.slider("Corte (ω/π)", 0.05, 0.6, 0.15, 0.05, key="cmp_fc")
entrada = c3.selectbox("Entrada", ["Pulso rectangular", "Escalón", "Pulso triangular",
                                   "Dos tonos"], key="cmp_x")
n = np.arange(200)
x = {
    "Pulso rectangular": ((n >= 50) & (n < 110)).astype(float),
    "Escalón": (n >= 50).astype(float),
    "Pulso triangular": np.clip(1 - np.abs(n - 90) / 40, 0, None),
    "Dos tonos": np.sin(0.05 * np.pi * n) + 0.5 * np.sin(0.12 * np.pi * n),
}[entrada]
h_lin = signal.firwin(m_cmp, fc_cmp)
h_min = fir.fase_minima(h_lin)
st.pyplot(plots_teoria.comparar_fase(h_lin, h_min, x))
st.markdown(
    """
* **Fase lineal (simétrico):** las oscilaciones antes y después del salto son **iguales**
  (simétricas) y la salida es la entrada suavizada y retrasada. Es lo que se busca en audio de
  alta fidelidad, en imágenes (¡los bordes no se desplazan!) y en comunicaciones.
* **Fase mínima (no simétrico):** la energía del kernel se concentra al principio, así que
  responde **antes** (menos latencia, útil en tiempo real), pero las oscilaciones son asimétricas
  y la forma cambia.
"""
)

# ===========================================================================
st.header("Simetría en 2D")
# ===========================================================================
st.markdown(
    r"""
En 2D un kernel **centrado y simétrico** respecto a su centro ($h[m,n] = h[-m,-n]$) tiene
transformada de Fourier **real**: su fase es 0 (o π), el filtro tiene **fase cero** y **no
desplaza** nada de la imagen. Además, convolución y correlación dan lo mismo. Un kernel
**asimétrico** tiene $H$ compleja: su fase **mueve** las estructuras o crea efectos
direccionales (relieve, bordes con signo).
"""
)
filas = []
rng = np.random.default_rng(0)
prueba = rng.random((32, 32))
for nombre in kernels.KERNELS_2D:
    if nombre.startswith("Personalizado"):
        continue
    k = kernels.kernel_2d(nombre, 5)
    centrado = np.roll(np.pad(k, (0, 27)), (-2, -2), axis=(0, 1))  # centro del kernel en (0, 0)
    H = np.fft.fft2(centrado)
    iguales = np.allclose(conv.aplicar_2d(prueba, k, "Convolución"),
                          conv.aplicar_2d(prueba, k, "Correlación"))
    filas.append({
        "Kernel (5×5)": nombre,
        "Simétrico 180°": "✅" if np.allclose(k, np.flip(k)) else "❌",
        "max |Im H| (fase)": f"{np.abs(H.imag).max():.3f}",
        "¿Convolución = correlación?": "✅ sí" if iguales else "❌ no",
    })
st.dataframe(filas, hide_index=True, width="stretch")

st.subheader("Un kernel asimétrico desplaza la imagen")
c1, c2 = st.columns([1, 3])
tam = c1.slider("Tamaño del kernel", 3, 15, 9, 2, key="sim_tam")
simetrico = np.ones((tam, tam)) / tam**2
asimetrico = np.zeros((tam, tam))
asimetrico[:, tam // 2:] = 1
asimetrico /= asimetrico.sum()
c1.caption("Los dos kernels promedian píxeles; el asimétrico sólo toma los de un lado del centro.")
img = samples.cuadrado(64)
fig = Figure(figsize=(9, 3.3))
axs = fig.subplots(1, 3)
cy0, cx0 = ndimage.center_of_mass(img)
for ax, (datos, titulo) in zip(axs, [(img, "Entrada"),
                                     (conv.aplicar_2d(img, simetrico), "Promedio simétrico"),
                                     (conv.aplicar_2d(img, asimetrico), "Promedio asimétrico")]):
    ax.imshow(datos, cmap="gray", vmin=0, vmax=1)
    cy, cx = ndimage.center_of_mass(datos)
    ax.plot(cx0, cy0, "c+", markersize=14, markeredgewidth=2)
    ax.plot(cx, cy, "rx", markersize=10, markeredgewidth=2)
    ax.set_title(f"{titulo}\ncentro desplazado {cx - cx0:+.1f} px", fontsize=10)
    ax.axis("off")
fig.tight_layout()
c2.pyplot(fig)
c2.caption("✚ cian: centro original · ✕ rojo: centro del resultado. El kernel simétrico "
           "desenfoca sin mover; el asimétrico también desplaza la imagen (efecto de su fase).")
