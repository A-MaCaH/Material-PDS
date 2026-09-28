"""Pruebas de humo de las páginas con el AppTest de Streamlit."""

from streamlit.testing.v1 import AppTest

from core import kernels


def _sin_errores(at: AppTest):
    assert not at.exception, [e.message for e in at.exception]


def test_inicio():
    at = AppTest.from_file("../paginas/inicio.py").run()
    _sin_errores(at)


def test_imagenes_recorre_opciones():
    at = AppTest.from_file("../paginas/imagenes.py", default_timeout=60).run()
    _sin_errores(at)

    at.sidebar.radio[0].set_value("Sintética").run()
    _sin_errores(at)

    for nombre in kernels.KERNELS_2D:
        at.selectbox(key="img_preset").set_value(nombre).run()
        _sin_errores(at)

    at.selectbox(key="img_n").set_value(7).run()
    at.checkbox(key="img_norm").check().run()
    for radio in at.main.radio:
        for opcion in radio.options:
            radio.set_value(opcion).run()
            _sin_errores(at)

    # Relleno y paso.
    at.selectbox(key="img_n").set_value(3).run()
    for modo in at.radio(key="img_modo_relleno").options:
        at.radio(key="img_modo_relleno").set_value(modo).run()
        for s in [1, 2, 5]:
            at.number_input(key="img_s").set_value(s).run()
            _sin_errores(at)
    at.number_input(key="img_p").set_value(10).run()
    at.checkbox(key="img_ver_relleno").check().run()
    _sin_errores(at)
    assert any("= \\mathbf" in l.value for l in at.latex)
    at.radio(key="img_modo_relleno").set_value("'Misma' automático").run()
    at.number_input(key="img_s").set_value(1).run()

    # Imagen a color: aparece el selector de canal.
    at.sidebar.radio[0].set_value("Precargada (scikit-image)").run()
    at.sidebar.selectbox[0].set_value("Astronauta (astronaut)").run()
    at.sidebar.checkbox[0].uncheck().run()
    _sin_errores(at)
    assert any(r.label == "Canal" for r in at.main.radio)


def test_audio_recorre_opciones():
    at = AppTest.from_file("../paginas/audio.py", default_timeout=60).run()
    _sin_errores(at)

    for sonido in ["Clics (impulsos)", "Barrido de frecuencia (chirp)"]:
        at.sidebar.selectbox[0].set_value(sonido).run()
        _sin_errores(at)

    for nombre in at.selectbox(key="aud_preset").options:
        at.selectbox(key="aud_preset").set_value(nombre).run()
        _sin_errores(at)

    at.selectbox(key="aud_preset").set_value("Pasa-bajas (FIR)").run()
    for clave in ["aud_op", "aud_modo"]:
        for opcion in at.radio(key=clave).options:
            at.radio(key=clave).set_value(opcion).run()
            _sin_errores(at)
    at.checkbox(key="aud_norm").uncheck().run()
    _sin_errores(at)

    # Laboratorio
    for op in at.radio(key="lab_op").options:
        at.radio(key="lab_op").set_value(op).run()
        for n in [0, 5, 11]:
            at.slider(key="lab_n").set_value(n).run()
            _sin_errores(at)
    at.text_input(key="lab_h").input("hola").run()
    _sin_errores(at)


def test_tipos_convolucion():
    at = AppTest.from_file("../paginas/tipos_convolucion.py", default_timeout=120).run()
    _sin_errores(at)
    for L in [3, 6, 8]:
        at.slider(key="circ_L").set_value(max(L, at.slider(key="circ_L").min)).run()
        _sin_errores(at)
    for s, p, d in [(1, 0, 1), (2, 1, 2), (3, 2, 3), (1, 0, 3)]:
        at.slider(key="cnn_s").set_value(s)
        at.slider(key="cnn_p").set_value(p)
        at.slider(key="cnn_d").set_value(d).run()
        _sin_errores(at)
    at.slider(key="cnn_s").set_value(2)
    at.slider(key="cnn_p").set_value(0)
    at.slider(key="cnn_d").set_value(1).run()
    at.button(key="cnn_gif_btn").click().run()
    _sin_errores(at)
    at.select_slider(key="prop_tam").set_value(31).run()
    _sin_errores(at)


def test_filtros_fir():
    at = AppTest.from_file("../paginas/filtros_fir.py", default_timeout=120).run()
    _sin_errores(at)
    for opcion in at.selectbox(key="fir_opcion").options:
        at.selectbox(key="fir_opcion").set_value(opcion).run()
        _sin_errores(at)
    at.selectbox(key="fir_opcion").set_value("Diseñar con firwin (ventana)").run()
    at.selectbox(key="fir_tipo").set_value("pasa-altas").run()
    at.slider(key="fir_m").set_value(30).run()
    _sin_errores(at)
    for entrada in at.selectbox(key="cmp_x").options:
        at.selectbox(key="cmp_x").set_value(entrada).run()
        _sin_errores(at)


def test_animaciones():
    at = AppTest.from_file("../paginas/animaciones.py", default_timeout=120).run()
    _sin_errores(at)
    at.button(key="an1_btn").click().run()
    _sin_errores(at)
    at.selectbox(key="an2_k").set_value("Personalizado").run()
    at.text_input(key="an2_k_txt").input("1 2; 3").run()  # filas desiguales -> aviso
    _sin_errores(at)
    assert at.warning
    at.text_input(key="an2_k_txt").input("1 0; 0 -1").run()
    at.selectbox(key="an2_img").set_value("Números 1–16 (4×4)").run()
    at.button(key="an2_btn").click().run()
    _sin_errores(at)
    for nombre in at.selectbox(key="an_rot_k").options[:3]:
        at.selectbox(key="an_rot_k").set_value(nombre).run()
        _sin_errores(at)


def test_tiempo_real_carga(monkeypatch):
    # streamlit-webrtc necesita el servidor real; aquí se sustituye por un doble.
    import types

    import streamlit_webrtc
    falso = lambda **kw: types.SimpleNamespace(state=types.SimpleNamespace(playing=False))
    monkeypatch.setattr(streamlit_webrtc, "webrtc_streamer", falso)

    at = AppTest.from_file("../paginas/tiempo_real.py", default_timeout=60).run()
    _sin_errores(at)
    for nombre in ["Reverberación sintética", "Pasa-banda (FIR)"]:
        at.selectbox(key="rt_aud_preset").set_value(nombre).run()
        _sin_errores(at)
    at.selectbox(key="rt_img_preset").set_value("Sobel X").run()
    at.checkbox(key="rt_img_gris").check().run()
    at.checkbox(key="rt_aud_crudo").uncheck().run()
    _sin_errores(at)
    fa = at.session_state["filtro_audio"]
    assert len(fa._h_base) == 201  # el pasa-banda elegido llegó al filtro de audio
