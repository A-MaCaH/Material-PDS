"""Pruebas del núcleo. Ejecutar con:  python -m pytest tests"""

import numpy as np
import pytest

from core import convolution as conv
from core import kernels, samples


@pytest.mark.parametrize("nombre", list(samples.IMAGENES_SKIMAGE) + list(samples.IMAGENES_SINTETICAS))
def test_imagenes_cargan(nombre):
    img = samples.preparar_imagen(samples.cargar_imagen(nombre), gris=True, lado_max=256)
    assert img.ndim == 2 and max(img.shape) <= 256
    assert 0 <= img.min() and img.max() <= 1


@pytest.mark.parametrize("borde", list(conv.BORDES))
@pytest.mark.parametrize("operacion", conv.OPERACIONES)
@pytest.mark.parametrize("nombre", list(kernels.KERNELS_2D))
def test_manual_igual_a_scipy(nombre, operacion, borde):
    rng = np.random.default_rng(0)
    img = rng.random((20, 25))
    k = kernels.kernel_2d(nombre, 5) + rng.random((5, 5)) * 0.1  # rompe la simetría
    rapido = conv.aplicar_2d(img, k, operacion, borde)
    manual = conv.aplicar_2d_manual(img, k, operacion, borde)
    np.testing.assert_allclose(manual, rapido, atol=1e-12)


@pytest.mark.parametrize("operacion", conv.OPERACIONES)
def test_detalle_pixel_coincide(operacion):
    rng = np.random.default_rng(1)
    img = rng.random((15, 15))
    k = rng.random((3, 3))
    y = conv.aplicar_2d(img, k, operacion, "Espejo")
    for i, j in [(0, 0), (7, 3), (14, 14)]:
        assert conv.detalle_pixel(img, k, i, j, operacion, "Espejo")["suma"] == pytest.approx(y[i, j])


def test_impulso_reproduce_kernel():
    """La convolución con un impulso devuelve el kernel (respuesta al impulso)."""
    k = kernels.kernel_2d("Sobel X", 3)
    y = conv.aplicar_2d(samples.impulso(9), k, "Convolución")
    np.testing.assert_allclose(y[3:6, 3:6], k)
    # La correlación lo devuelve volteado.
    y = conv.aplicar_2d(samples.impulso(9), k, "Correlación")
    np.testing.assert_allclose(y[3:6, 3:6], np.flip(k))


def test_color_por_canal():
    img = samples.preparar_imagen(samples.cargar_imagen("Astronauta (astronaut)"), gris=False, lado_max=64)
    y = conv.aplicar_2d(img, kernels.kernel_2d("Gaussiano", 5), "Convolución")
    assert y.shape == img.shape


@pytest.mark.parametrize("borde", list(conv.BORDES))
@pytest.mark.parametrize("operacion", conv.OPERACIONES)
@pytest.mark.parametrize("color", [False, True])
def test_relleno_paso_por_defecto_igual_a_misma(borde, operacion, color):
    rng = np.random.default_rng(3)
    img = rng.random((20, 17, 3) if color else (20, 17))
    k = rng.random((5, 5))
    np.testing.assert_allclose(conv.aplicar_2d_relleno_paso(img, k, operacion, borde),
                               conv.aplicar_2d(img, k, operacion, borde), atol=1e-12)


@pytest.mark.parametrize("i,k,p,s", [(20, 3, 0, 1), (20, 3, 1, 2), (21, 5, 0, 3), (20, 5, 4, 2), (9, 7, 3, 4)])
def test_relleno_paso_tamano_y_valores(i, k, p, s):
    rng = np.random.default_rng(4)
    img, ker = rng.random((i, i + 3)), rng.random((k, k))
    y = conv.aplicar_2d_relleno_paso(img, ker, "Convolución", "Ceros", (p, p), s)
    assert y.shape == (conv.tamano_salida(i, k, p, s), conv.tamano_salida(i + 3, k, p, s))
    # Coincide con la implementación "estilo CNN" (bucle explícito, relleno con ceros).
    np.testing.assert_allclose(y, conv.convolucion_2d_cnn(img, ker, "Convolución", s, p), atol=1e-12)
    for fi, cj in [(0, 0), (y.shape[0] - 1, y.shape[1] - 1)]:
        d = conv.detalle_pixel(img, ker, fi, cj, "Convolución", "Ceros", (p, p), s)
        assert d["suma"] == pytest.approx(y[fi, cj])
