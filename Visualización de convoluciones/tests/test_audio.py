"""Pruebas del núcleo de audio (1D)."""

import io

import numpy as np
import pytest
import soundfile as sf

from core import audio, kernels
from core import convolution as conv


@pytest.mark.parametrize("nombre", list(kernels.KERNELS_1D))
def test_kernels_1d_construyen(nombre):
    h = kernels.kernel_1d(nombre, audio.SR)
    assert h.ndim == 1 and len(h) >= 1 and np.all(np.isfinite(h))


def test_pasabajas_atenua_agudos():
    h = kernels.kernel_1d("Pasa-bajas (FIR)", audio.SR, fc=500, taps=301)
    grave = conv.aplicar_1d(audio.tono(f=100), h)
    agudo = conv.aplicar_1d(audio.tono(f=5000), h)
    assert np.std(grave) > 50 * np.std(agudo)


def test_eco_posiciones():
    h = kernels.kernel_1d("Eco", 1000, retardo_ms=100, atenuacion=0.5, repeticiones=2)
    np.testing.assert_allclose(h[[0, 100, 200]], [1, 0.5, 0.25])
    assert np.count_nonzero(h) == 3


@pytest.mark.parametrize("operacion", conv.OPERACIONES)
def test_paso_1d_coincide_con_numpy(operacion):
    rng = np.random.default_rng(0)
    x, h = rng.standard_normal(12), rng.standard_normal(4)
    ref = np.convolve(x, h) if operacion == "Convolución" else np.correlate(x, h, "full")
    y = conv.aplicar_1d(x, h, operacion)
    np.testing.assert_allclose(y, ref, atol=1e-10)
    for n in range(len(y)):
        assert conv.paso_1d(x, h, n, operacion)["suma"] == pytest.approx(ref[n])


def test_modo_misma_duracion():
    x = np.ones(50)
    assert len(conv.aplicar_1d(x, np.ones(10), modo=conv.MODOS_1D[1])) == 50


@pytest.mark.parametrize("nombre", list(audio.SONIDOS))
def test_sonidos(nombre):
    x = audio.cargar_sonido(nombre)
    assert len(x) > audio.SR and np.max(np.abs(x)) <= 1


def test_leer_audio_remuestrea_y_mono():
    fs = 44100
    estereo = np.stack([audio.tono(fs, 440, 1.0)] * 2, axis=1)
    buffer = io.BytesIO()
    sf.write(buffer, estereo, fs, format="WAV")
    x = audio.leer_audio(buffer.getvalue())
    assert x.ndim == 1 and abs(len(x) - audio.SR) <= 1
    assert len(audio.a_wav(x)) > 0
