import numpy as np
import streamlit as st

from core import audio, plots
from core import convolution as conv
from core.ui import editor_kernel_1d, parsear_lista

SR = audio.SR

st.title("🔊 Convolución en audio")

tab_audio, tab_lab = st.tabs(["🎵 Audio", "🧮 Laboratorio paso a paso"])


@st.cache_data
def _sonido(nombre: str) -> np.ndarray:
    return audio.cargar_sonido(nombre)


@st.cache_data
def _leer(datos: bytes, max_segundos: float) -> np.ndarray:
    return audio.leer_audio(datos, SR, max_segundos)


# ===========================================================================
# Pestaña 1: audio
# ===========================================================================
with st.sidebar:
    st.header("1. Audio de entrada")
    fuente = st.radio("Fuente", ["Sonido de ejemplo", "Subir archivo", "Grabar con el micrófono"])
    max_seg = st.slider("Duración máxima (s)", 2, 30, 15)
    x = None
    if fuente == "Sonido de ejemplo":
        x = _sonido(st.selectbox("Sonido", list(audio.SONIDOS)))
    elif fuente == "Subir archivo":
        archivo = st.file_uploader("Audio", type=["wav", "flac", "ogg", "mp3"])
        if archivo is not None:
            x = _leer(archivo.getvalue(), max_seg)
    else:
        grabacion = st.audio_input("Graba un fragmento")
        if grabacion is not None:
            x = _leer(grabacion.getvalue(), max_seg)
    if x is not None:
        x = x[:max_seg * SR]
        st.caption(f"{len(x) / SR:.2f} s · {len(x)} muestras · {SR} Hz")

with tab_audio:
    if x is None or len(x) == 0:
        st.info("Elige, sube o graba un audio en la barra lateral.")
    else:
        col_k, col_op = st.columns([3, 2])
        with col_k:
            st.subheader("2. Diseña el kernel h[n]")
            h = editor_kernel_1d("aud", SR)
        with col_op:
            st.subheader("3. Operación")
            operacion = st.radio("Operación", conv.OPERACIONES, horizontal=True, key="aud_op")
            modo = st.radio("Longitud de la salida", conv.MODOS_1D, key="aud_modo",
                            help="La salida completa incluye la 'cola' del eco o la reverberación.")
            norm = st.checkbox("Normalizar el volumen de la salida", value=True, key="aud_norm",
                               help="Desmárcalo para escuchar cuánto atenúa (o amplifica) el filtro. "
                                    "Los valores fuera de [-1, 1] se recortan (saturación).")
            st.caption(f"x: N = {len(x)} muestras · h: M = {len(h)} muestras "
                       f"({len(h) / SR * 1000:.1f} ms)")

        y = conv.aplicar_1d(x, h, operacion, modo)
        y_play = audio.normalizar(y) if norm else y

        st.subheader("4. Escucha el resultado")
        c1, c2 = st.columns(2)
        c1.markdown("**Entrada x[n]**")
        c1.audio(audio.a_wav(x), format="audio/wav")
        c2.markdown(f"**Salida y[n] = x {'*' if operacion == 'Convolución' else '⋆'} h**")
        c2.audio(audio.a_wav(y_play), format="audio/wav")
        if not norm and np.max(np.abs(y)) > 1:
            st.warning(f"La salida alcanza {np.max(np.abs(y)):.2f}: se escuchará saturada. "
                       "Activa *Normalizar* o baja la ganancia del kernel.")

        st.subheader("5. Visualización")
        t_onda, t_kernel, t_esp, t_spec = st.tabs(
            ["Formas de onda", "Kernel", "Espectros", "Espectrogramas"])
        with t_onda:
            st.pyplot(plots.formas_de_onda([("Entrada x[n]", x, plots.COLOR_X),
                                            ("Salida y[n]", y, plots.COLOR_Y)], SR))
        with t_kernel:
            st.pyplot(plots.kernel_1d(h, SR))
            st.caption("La respuesta en frecuencia dice cuánto amplifica o atenúa el kernel "
                       "cada frecuencia (0 dB = sin cambio).")
        with t_esp:
            log = st.checkbox("Eje de frecuencia logarítmico", value=True)
            st.pyplot(plots.espectros(x, h, y, SR, log))
            st.info("**Teorema de convolución:** convolucionar en el tiempo equivale a "
                    "multiplicar en frecuencia, Y(f) = X(f)·H(f). En dB el producto se "
                    "convierte en suma: |Y|dB = |X|dB + |H|dB.")
        with t_spec:
            st.pyplot(plots.espectrogramas([("Entrada x", x), ("Salida y", y)], SR))

# ===========================================================================
# Pestaña 2: laboratorio con señales cortas
# ===========================================================================
with tab_lab:
    st.markdown("Con señales **cortas** se puede seguir la convolución muestra por muestra: "
                "el kernel se voltea, se desliza sobre x, se multiplica y se suma.")
    c1, c2, c3 = st.columns([2, 2, 1])
    xl = parsear_lista(c1.text_input("x[n]", "0, 1, 2, 3, 2, 1, 0, 0, -1, -1", key="lab_x"))
    hl = parsear_lista(c2.text_input("h[n]", "1, 0.5, 0.25", key="lab_h"))
    op_lab = c3.radio("Operación", conv.OPERACIONES, key="lab_op")

    if len(xl) == 0 or len(hl) == 0:
        st.warning("Escribe al menos un número en x y en h.")
    else:
        yl = conv.aplicar_1d(xl, hl, op_lab)
        n = st.slider("Muestra de salida n", 0, len(yl) - 1, min(2, len(yl) - 1), key="lab_n")
        paso = conv.paso_1d(xl, hl, n, op_lab)
        st.pyplot(plots.laboratorio_1d(xl, hl, yl, n, paso, op_lab))

        m = len(hl)
        indice = (lambda k: n - k) if op_lab == "Convolución" else (lambda k: k - n + m - 1)
        simbolico = " + ".join(f"x[{k}]·h[{indice(k)}]" for k, _, _ in paso["terminos"]) or "0"
        numerico = " + ".join(f"({a:g})({b:g})" for _, a, b in paso["terminos"]) or "0"
        st.success(f"**y[{n}]** = {simbolico}  \n= {numerico}  \n= **{paso['suma']:g}**")

        with st.expander("Ver la salida completa"):
            st.write(f"Longitud: N + M − 1 = {len(xl)} + {m} − 1 = **{len(yl)}**")
            st.code("y = [" + ", ".join(f"{v:g}" for v in np.round(yl, 6)) + "]")
            funcion = "np.convolve" if op_lab == "Convolución" else "np.correlate"
            ref = np.convolve(xl, hl) if op_lab == "Convolución" else np.correlate(xl, hl, "full")
            st.write(f"Comparación con `{funcion}`: error máximo "
                     f"`{np.abs(ref - yl).max():.1e}`")
