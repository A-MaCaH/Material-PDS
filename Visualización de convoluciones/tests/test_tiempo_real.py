"""Pruebas de los procesadores en tiempo real (sin navegador)."""

import av
import numpy as np
import pytest

from core import convolution as conv
from core import kernels
from core.tiempo_real import FiltroAudio, FiltroVideo


@pytest.mark.parametrize("n", [3, 9])  # 3x3 usa ndimage, 9x9 usa FFT
@pytest.mark.parametrize("borde", list(conv.BORDES))
@pytest.mark.parametrize("operacion", conv.OPERACIONES)
@pytest.mark.parametrize("color", [False, True])
def test_rapido_igual_a_referencia(n, borde, operacion, color):
    rng = np.random.default_rng(0)
    img = rng.random((30, 40, 3) if color else (30, 40))
    k = kernels.kernel_2d("Relieve (emboss)", n) + rng.random((n, n)) * 0.1
    np.testing.assert_allclose(conv.aplicar_2d_rapido(img, k, operacion, borde),
                               conv.aplicar_2d(img, k, operacion, borde), atol=1e-10)


@pytest.mark.parametrize("h", [
    np.array([0.7]),                                                     # M = 1
    kernels.kernel_1d("Pasa-bajas (FIR)", 48000),                        # M < B
    kernels.kernel_1d("Eco", 48000, retardo_ms=50, atenuacion=0.6, repeticiones=3),  # varias particiones
    np.random.default_rng(2).standard_normal(30000),                     # M > señal completa
], ids=["M=1", "M<B", "eco", "M>N"])
def test_overlap_add_igual_a_convolucion_completa(h):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(960 * 20)
    fa = FiltroAudio()
    fa.configurar_kernel(h, 48000)
    y = np.concatenate([fa.procesar_bloque(b, 48000) for b in np.split(x, 20)])
    np.testing.assert_allclose(y, np.convolve(x, h)[:len(x)], atol=1e-9)


def test_kernel_se_remuestrea():
    fa = FiltroAudio()
    fa.configurar_kernel(kernels.kernel_1d("Eco", 48000, retardo_ms=100, repeticiones=1), 48000)
    assert abs(len(fa._kernel(16000)) - 1601) <= 2


def test_grabacion():
    fa = FiltroAudio()
    fa.configurar(grabando=True, mezcla=0.0)
    for _ in range(5):
        fa.procesar_bloque(np.ones(100), 8000)
    x, y, sr = fa.grabacion()
    assert len(x) == len(y) == 500 and sr == 8000
    np.testing.assert_allclose(y, x)  # mezcla 0 = señal original
    fa.borrar_grabacion()
    assert fa.grabacion() is None


@pytest.mark.parametrize("formato,layout", [("s16", "stereo"), ("s16", "mono"), ("fltp", "stereo")])
def test_cuadro_de_audio(formato, layout):
    canales = 2 if layout == "stereo" else 1
    n = 960
    if formato == "s16":
        datos = (np.sin(np.arange(n * canales) / 10) * 10000).astype(np.int16).reshape(1, -1)
    else:
        datos = np.sin(np.arange(n * canales) / 10).astype(np.float32).reshape(canales, n)
    frame = av.AudioFrame.from_ndarray(datos, format=formato, layout=layout)
    frame.sample_rate = 48000
    fa = FiltroAudio()
    fa.configurar_kernel(kernels.kernel_1d("Pasa-bajas (FIR)", 48000), 48000)
    salida = fa(frame)
    assert salida.samples == n and salida.sample_rate == 48000
    assert salida.layout.name == layout


def test_cuadro_de_video():
    rgb = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    fv = FiltroVideo()
    fv.configurar(kernel=kernels.kernel_2d("Sobel X", 3), reduccion=2, lado_a_lado=True, gris=True)
    salida = fv(frame).to_ndarray(format="rgb24")
    assert salida.shape == (240, 640, 3)
    assert fv.ultimo[0].shape == (240, 320)
