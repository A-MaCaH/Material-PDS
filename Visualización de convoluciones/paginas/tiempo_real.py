import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from core import audio, plots
from core import convolution as conv
from core.tiempo_real import FiltroAudio, FiltroVideo
from core.ui import editor_kernel_1d, editor_kernel_2d

SR_MICROFONO = 48000  # frecuencia típica de WebRTC; si llega otra, el kernel se remuestrea

RTC = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
TRADUCCIONES = {
    "start": "▶ Iniciar", "stop": "■ Detener", "select_device": "Elegir dispositivo",
    "media_api_not_available": "El navegador no permite acceder a la cámara/micrófono.",
    "device_ask_permission": "Permite el acceso a la cámara/micrófono en el navegador.",
    "device_not_available": "Dispositivo no disponible.",
    "device_access_denied": "Acceso denegado al dispositivo.",
    "turn_camera_on": "Encender cámara", "turn_camera_off": "Apagar cámara",
    "mute_microphone": "Silenciar micrófono", "unmute_microphone": "Activar micrófono",
    "select_camera": "Elegir cámara", "select_microphone": "Elegir micrófono",
}

# Los filtros viven en la sesión: así conservan su estado (la "cola" del audio,
# el último cuadro de video) entre interacciones con la interfaz.
if "filtro_video" not in st.session_state:
    st.session_state.filtro_video = FiltroVideo()
if "filtro_audio" not in st.session_state:
    st.session_state.filtro_audio = FiltroAudio()
fv: FiltroVideo = st.session_state.filtro_video
fa: FiltroAudio = st.session_state.filtro_audio

st.title("🎥 Convolución en tiempo real")
st.caption("Pulsa **▶ Iniciar** y permite el acceso a la cámara o al micrófono. Puedes cambiar "
           "el kernel mientras se transmite: el efecto se aplica al instante.")

tab_cam, tab_mic = st.tabs(["🎥 Cámara (kernel 2D)", "🎙️ Micrófono (kernel 1D)"])

# ===========================================================================
# Cámara
# ===========================================================================
with tab_cam:
    col_video, col_kernel = st.columns([3, 2])
    with col_kernel:
        st.subheader("Kernel 2D")
        kernel = editor_kernel_2d("rt_img")
        with st.expander("Opciones", expanded=True):
            operacion = st.radio("Operación", conv.OPERACIONES, horizontal=True, key="rt_img_op")
            borde = st.radio("Borde", list(conv.BORDES), index=1, horizontal=True, key="rt_img_borde")
            visual = st.selectbox("Visualización", conv.METODOS_VISUALIZACION, key="rt_img_vis")
            reduccion = st.select_slider(
                "Reducción de resolución", [1, 2, 3, 4], value=2, key="rt_img_red",
                help="Procesa 1 de cada N píxeles por lado. Súbelo si el video va lento "
                     "(sobre todo con kernels grandes).")
            c1, c2, c3 = st.columns(3)
            gris = c1.checkbox("Grises", key="rt_img_gris")
            espejo = c2.checkbox("Espejo", value=True, key="rt_img_espejo")
            lado_a_lado = c3.checkbox("Lado a lado", value=True, key="rt_img_lado",
                                      help="Muestra la entrada (izquierda) junto a la salida.")

    fv.configurar(kernel=kernel.astype(np.float32), operacion=operacion, borde=borde,
                  visual=visual, gris=gris, reduccion=reduccion, espejo=espejo,
                  lado_a_lado=lado_a_lado)

    with col_video:
        st.subheader("Video")
        ctx_video = webrtc_streamer(
            key="camara",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC,
            media_stream_constraints={"video": True, "audio": False},
            video_frame_callback=fv,
            async_processing=True,
            translations=TRADUCCIONES,
        )
        if lado_a_lado:
            st.caption("Izquierda: entrada x · Derecha: salida y = x * h")

        if st.button("📸 Capturar cuadro y ver su espectro", disabled=not ctx_video.state.playing):
            st.session_state.captura = fv.ultimo
        captura = st.session_state.get("captura")

    if captura is not None:
        st.subheader("Cuadro capturado")
        x_cap, y_cap = captura
        c1, c2 = st.columns(2)
        c1.image(x_cap, caption="Entrada", clamp=True, width="stretch")
        c2.image(y_cap, caption="Salida", clamp=True, width="stretch")
        lum = (lambda a: a if a.ndim == 2 else a @ np.array([0.2125, 0.7154, 0.0721]))
        # Se recalcula sin normalizar la visualización para que el espectro sea el real.
        y_real = conv.aplicar_2d_rapido(lum(x_cap), kernel, operacion, borde)
        st.pyplot(plots.espectros_2d(lum(x_cap), kernel, y_real))

# ===========================================================================
# Micrófono
# ===========================================================================
with tab_mic:
    st.warning("🎧 **Usa audífonos.** Con bocinas, el micrófono capta la salida y se forma un "
               "lazo de retroalimentación (acoplamiento o *feedback*).")
    col_ctrl, col_kernel = st.columns([2, 3])
    with col_kernel:
        st.subheader("Kernel 1D")
        h = editor_kernel_1d("rt_aud", SR_MICROFONO)
        st.pyplot(plots.kernel_1d(h, SR_MICROFONO))

    with col_ctrl:
        st.subheader("Micrófono")
        mezcla = st.slider("Mezcla original ↔ procesado", 0.0, 1.0, 1.0, 0.05, key="rt_aud_mezcla",
                           help="0 = sólo tu voz original, 1 = sólo la salida del filtro.")
        ganancia = st.slider("Volumen de salida", 0.0, 4.0, 1.0, 0.1, key="rt_aud_gan")
        crudo = st.checkbox("Desactivar procesamiento del navegador", value=True, key="rt_aud_crudo",
                            help="Desactiva la cancelación de eco, supresión de ruido y control "
                                 "automático de ganancia del navegador, que alteran la señal.")
        grabando = st.toggle("⏺ Grabar la sesión", key="rt_aud_grabar",
                             help=f"Guarda la entrada y la salida (máximo "
                                  f"{FiltroAudio.MAX_GRABACION_S} s) para escucharlas después.")

        fa.configurar_kernel(h, SR_MICROFONO)
        fa.configurar(mezcla=mezcla, ganancia=ganancia, grabando=grabando)

        restricciones_audio = ({"echoCancellation": False, "noiseSuppression": False,
                                "autoGainControl": False} if crudo else True)
        ctx_audio = webrtc_streamer(
            key=f"microfono_{crudo}",  # otra clave para renegociar si cambian las restricciones
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC,
            media_stream_constraints={"video": False, "audio": restricciones_audio},
            audio_frame_callback=fa,
            async_processing=True,
            translations=TRADUCCIONES,
        )
        st.caption(f"Kernel: {len(h)} muestras = {len(h) / SR_MICROFONO * 1000:.1f} ms a "
                   f"{SR_MICROFONO // 1000} kHz. El audio llega en bloques de ~20 ms y se "
                   "procesa con *overlap-add*; la red añade unos 100–300 ms de latencia.")

    st.subheader("Grabación")
    c1, c2 = st.columns(2)
    mostrar = c1.button("🔊 Mostrar la grabación")
    if c2.button("🗑️ Borrar la grabación"):
        fa.borrar_grabacion()
        st.session_state.pop("grabacion", None)
    if mostrar:
        st.session_state.grabacion = fa.grabacion()
        if st.session_state.grabacion is None:
            st.info("Aún no hay nada grabado: activa *Grabar la sesión* y pulsa ▶ Iniciar.")

    grabacion = st.session_state.get("grabacion")
    if grabacion is not None:
        x_g, y_g, sr_g = grabacion
        c1, c2 = st.columns(2)
        c1.markdown("**Entrada (micrófono)**")
        c1.audio(audio.a_wav(x_g, sr_g), format="audio/wav")
        c2.markdown("**Salida (filtrada)**")
        c2.audio(audio.a_wav(y_g, sr_g), format="audio/wav")
        st.pyplot(plots.formas_de_onda([("Entrada x[n]", x_g, plots.COLOR_X),
                                        ("Salida y[n]", y_g, plots.COLOR_Y)], sr_g))
        st.pyplot(plots.espectrogramas([("Entrada x", x_g), ("Salida y", y_g)], sr_g))
