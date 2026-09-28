"""Pruebas de las funciones de teoría: tipos de convolución, FIR y animaciones."""

import io

import numpy as np
import pytest
from PIL import Image
from scipy import signal

from core import animaciones as an
from core import convolution as conv
from core import fir


# ---------------------------------------------------------------- circular
def test_circular_sin_aliasing_igual_a_lineal():
    rng = np.random.default_rng(0)
    x, h = rng.standard_normal(10), rng.standard_normal(4)
    lineal = np.convolve(x, h)
    np.testing.assert_allclose(conv.circular_1d(x, h, len(lineal)), lineal, atol=1e-12)


@pytest.mark.parametrize("L", [10, 11, 12])
def test_circular_es_lineal_enrollada(L):
    rng = np.random.default_rng(1)
    x, h = rng.standard_normal(10), rng.standard_normal(4)
    directa = [sum(x[k] * h[(n - k) % L] for k in range(len(x)) if (n - k) % L < len(h))
               for n in range(L)]
    np.testing.assert_allclose(conv.circular_1d(x, h, L), directa, atol=1e-12)
    np.testing.assert_allclose(conv.circular_1d(x, h, L), conv.envolver(np.convolve(x, h), L), atol=1e-12)


def test_modos_lineales_longitudes():
    m = conv.modos_lineales(np.ones(8), np.ones(3))
    assert [len(m[k]) for k in ("full", "same", "valid")] == [10, 8, 6]


# ---------------------------------------------------------------- CNN
@pytest.mark.parametrize("operacion", conv.OPERACIONES)
def test_cnn_misma_igual_a_aplicar_2d(operacion):
    rng = np.random.default_rng(2)
    x, k = rng.random((7, 6)), rng.random((3, 3))
    np.testing.assert_allclose(conv.convolucion_2d_cnn(x, k, operacion, relleno=1),
                               conv.aplicar_2d(x, k, operacion, "Ceros"), atol=1e-12)


@pytest.mark.parametrize("i,k,s,p,d", [(7, 3, 2, 0, 1), (7, 3, 1, 0, 2), (8, 3, 2, 1, 1), (7, 3, 3, 2, 2)])
def test_cnn_tamano_de_salida(i, k, s, p, d):
    y = conv.convolucion_2d_cnn(np.ones((i, i)), np.ones((k, k)), paso=s, relleno=p, dilatacion=d)
    assert y.shape[0] == (i + 2 * p - d * (k - 1) - 1) // s + 1


def test_cnn_dilatacion_equivale_a_kernel_con_huecos():
    rng = np.random.default_rng(3)
    x, k = rng.random((9, 9)), rng.random((3, 3))
    con_huecos = np.zeros((5, 5))
    con_huecos[::2, ::2] = k
    np.testing.assert_allclose(conv.convolucion_2d_cnn(x, k, "Correlación", dilatacion=2),
                               conv.convolucion_2d_cnn(x, con_huecos, "Correlación"), atol=1e-12)


# ---------------------------------------------------------------- FIR
@pytest.mark.parametrize("nombre", list(fir.EJEMPLOS))
def test_ejemplos_fir_clasificados_como_dicen(nombre):
    esperado = nombre.split(" ·")[0].replace("Tipo ", "")
    tipo = fir.clasificar(fir.EJEMPLOS[nombre])
    assert tipo == (None if esperado == "No simétrico" else esperado)


@pytest.mark.parametrize("nombre", [n for n in fir.EJEMPLOS if n.startswith("Tipo")])
def test_ceros_forzados_y_retardo(nombre):
    h = fir.EJEMPLOS[nombre]
    tipo = fir.clasificar(h)
    H = lambda z: np.polyval(h[::-1], 1 / z)  # Σ h[n] z^-n
    if tipo in ("II", "III"):
        assert abs(H(-1)) < 1e-9
    if tipo in ("III", "IV"):
        assert abs(H(1)) < 1e-9
    r = fir.respuesta(h)
    zona = np.abs(r["mag_db"]) < 60  # fuera de los ceros el retardo es exactamente (M-1)/2
    np.testing.assert_allclose(r["retardo"][zona], (len(h) - 1) / 2, atol=1e-6)


def test_fase_minima_misma_magnitud():
    h = signal.firwin(31, 0.25)
    hm = fir.fase_minima(h)
    np.testing.assert_allclose(np.abs(np.fft.fft(hm, 512)), np.abs(np.fft.fft(h, 512)), atol=1e-3)
    assert fir.clasificar(hm) is None


# ---------------------------------------------------------------- animaciones
def _n_cuadros(gif: bytes) -> int:
    return Image.open(io.BytesIO(gif)).n_frames


def test_gif_1d():
    x, h = np.array([1.0, 2, 3]), np.array([1.0, -1])
    assert _n_cuadros(an.gif_1d(x, h, "Convolución")) == len(x) + len(h) - 1


@pytest.mark.parametrize("operacion", conv.OPERACIONES)
def test_gif_2d_resultado(operacion):
    x, k = an.IMAGENES_PEQUENAS["Esquina (5×5)"], an.KERNELS_PEQUENOS["Forma de L (3×3)"]
    gif, y = an.gif_2d(x, k, operacion, ms=50)
    np.testing.assert_allclose(y, conv.aplicar_2d(x, k, operacion), atol=1e-12)
    rotacion = 10 if operacion == "Convolución" else 0  # cuadros de introducción
    assert _n_cuadros(gif) == y.size + rotacion


def test_gif_2d_kernel_no_cuadrado():
    gif, y = an.gif_2d(np.ones((4, 4)), np.array([[1.0, -1.0]]), "Correlación")
    assert y.shape == (4, 3)


def test_gif_rotacion():
    assert _n_cuadros(an.gif_rotacion(np.arange(9.0).reshape(3, 3))) == 19
