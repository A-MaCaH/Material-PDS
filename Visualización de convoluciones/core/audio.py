"""Lectura de audio y sonidos de ejemplo sintéticos."""

import io
from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal

SR = 22050  # frecuencia de muestreo de trabajo (Hz)


def leer_audio(datos: bytes, sr: int = SR, max_segundos: float = 30) -> np.ndarray:
    """Lee WAV/FLAC/OGG/MP3, lo pasa a mono, lo remuestrea a ``sr`` y lo recorta."""
    x, fs = sf.read(io.BytesIO(datos), always_2d=True, dtype="float64")
    x = x.mean(axis=1)
    if fs != sr:
        g = gcd(int(fs), sr)
        x = signal.resample_poly(x, sr // g, int(fs) // g)
    return x[:int(max_segundos * sr)]


def a_wav(x: np.ndarray, sr: int = SR) -> bytes:
    """Codifica la señal como WAV de 16 bits (recorta a [-1, 1] sin reescalar,
    así se puede comparar el volumen real de la entrada y la salida)."""
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(x, -1, 1), sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def normalizar(x: np.ndarray, pico: float = 0.95) -> np.ndarray:
    """Escala la señal para que su valor absoluto máximo sea ``pico``."""
    m = np.max(np.abs(x)) if len(x) else 0
    return x * (pico / m) if m > 1e-12 else x


# ---------------------------------------------------------------------------
# Sonidos sintéticos
# ---------------------------------------------------------------------------
def _t(duracion, sr):
    return np.arange(int(duracion * sr)) / sr


def tono(sr=SR, f=440.0, duracion=2.0):
    return 0.5 * np.sin(2 * np.pi * f * _t(duracion, sr))


def acorde(sr=SR, duracion=2.0):
    """Do mayor (C4, E4, G4)."""
    t = _t(duracion, sr)
    return sum(0.25 * np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.00))


def chirp(sr=SR, duracion=4.0):
    """Barrido de 50 Hz a 10 kHz: muestra claramente qué frecuencias deja pasar un filtro."""
    t = _t(duracion, sr)
    return 0.5 * signal.chirp(t, f0=50, t1=duracion, f1=10000, method="logarithmic")


def ruido_blanco(sr=SR, duracion=2.0):
    return np.random.default_rng(0).uniform(-0.5, 0.5, int(duracion * sr))


def clics(sr=SR, duracion=3.0, periodo=1.0):
    """Impulsos aislados: al filtrarlos se escucha/ve la respuesta al impulso."""
    x = np.zeros(int(duracion * sr))
    x[::int(periodo * sr)] = 0.9
    return x


def melodia(sr=SR):
    """Melodía corta con armónicos y envolvente (suena parecido a un piano eléctrico)."""
    notas = [(261.63, .4), (293.66, .4), (329.63, .4), (349.23, .4),
             (392.00, .8), (329.63, .4), (261.63, .8)]
    partes = []
    for f, d in notas:
        t = _t(d, sr)
        env = np.exp(-4 * t) * np.minimum(1, t * 200)
        s = sum(np.sin(2 * np.pi * f * k * t) / k**1.5 for k in range(1, 6))
        partes.append(0.35 * env * s)
    return np.concatenate(partes)


def bateria(sr=SR):
    """Patrón de bombo y platillo: sonidos percusivos, ideales para eco y reverberación."""
    paso = int(0.25 * sr)
    x = np.zeros(paso * 8)
    t = _t(0.25, sr)
    bombo = np.sin(2 * np.pi * (60 + 90 * np.exp(-30 * t)) * t) * np.exp(-12 * t)
    platillo = np.random.default_rng(1).standard_normal(len(t)) * np.exp(-40 * t) * 0.3
    for i in range(8):
        x[i * paso:(i + 1) * paso] += platillo
        if i % 2 == 0:
            x[i * paso:(i + 1) * paso] += bombo
    return 0.6 * x


SONIDOS = {
    "Melodía sintética": melodia,
    "Batería sintética": bateria,
    "Clics (impulsos)": clics,
    "Barrido de frecuencia (chirp)": chirp,
    "Tono puro 440 Hz": tono,
    "Acorde Do mayor": acorde,
    "Ruido blanco": ruido_blanco,
}


def cargar_sonido(nombre: str, sr: int = SR) -> np.ndarray:
    return SONIDOS[nombre](sr)
