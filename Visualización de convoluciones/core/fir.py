"""Filtros FIR de fase lineal (tipos I a IV) y utilidades de análisis.

Un filtro FIR es simplemente un kernel 1D finito h[0..M−1]. Si sus
coeficientes son simétricos o antisimétricos respecto al centro, su
respuesta en frecuencia tiene **fase lineal**:

    H(e^{jω}) = A(ω) · e^{−jω(M−1)/2}            (simétrico)
    H(e^{jω}) = A(ω) · e^{j(π/2 − ω(M−1)/2)}     (antisimétrico)

con A(ω) real. Todas las frecuencias se retrasan lo mismo, (M−1)/2
muestras, así que la forma de la señal no se distorsiona.
"""

import warnings

import numpy as np
from scipy import signal

INFO_TIPOS = {
    "I": {
        "Simetría": "Simétrico: h[n] = h[M−1−n]",
        "Longitud M": "Impar",
        "Ceros forzados": "Ninguno",
        "Fase": "−ω(M−1)/2",
        "Sirve para": "Cualquier filtro: pasa-bajas, pasa-altas, pasa-banda, rechaza-banda",
    },
    "II": {
        "Simetría": "Simétrico: h[n] = h[M−1−n]",
        "Longitud M": "Par",
        "Ceros forzados": "z = −1  (ω = π)",
        "Fase": "−ω(M−1)/2",
        "Sirve para": "Pasa-bajas y pasa-banda. NO pasa-altas ni rechaza-banda",
    },
    "III": {
        "Simetría": "Antisimétrico: h[n] = −h[M−1−n]",
        "Longitud M": "Impar",
        "Ceros forzados": "z = 1 y z = −1  (ω = 0 y ω = π)",
        "Fase": "π/2 − ω(M−1)/2",
        "Sirve para": "Sólo pasa-banda: derivadores, transformador de Hilbert",
    },
    "IV": {
        "Simetría": "Antisimétrico: h[n] = −h[M−1−n]",
        "Longitud M": "Par",
        "Ceros forzados": "z = 1  (ω = 0)",
        "Fase": "π/2 − ω(M−1)/2",
        "Sirve para": "Pasa-altas, derivadores, Hilbert. NO pasa-bajas",
    },
}

_PB = signal.firwin(31, 0.25)

EJEMPLOS = {
    "Tipo I · promedio ponderado [1 2 3 2 1]/9": np.array([1, 2, 3, 2, 1]) / 9,
    "Tipo I · pasa-bajas FIR (31 coef.)": _PB,
    "Tipo I · pasa-altas FIR (31 coef.)": signal.firwin(31, 0.5, pass_zero=False),
    "Tipo II · promedio de 4 [1 1 1 1]/4": np.ones(4) / 4,
    "Tipo II · pasa-bajas FIR (30 coef.)": signal.firwin(30, 0.25),
    "Tipo III · derivada central [1 0 −1]/2": np.array([1, 0, -1]) / 2,
    "Tipo III · transformador de Hilbert (31)": signal.remez(31, [0.05, 0.45], [1], type="hilbert", fs=1),
    "Tipo IV · diferencia [1 −1]": np.array([1.0, -1.0]),
    "Tipo IV · derivador (30 coef.)": signal.remez(30, [0.0, 0.45], [1], type="differentiator", fs=1),
    "No simétrico · decaimiento exponencial": 0.4 * 0.6 ** np.arange(10),
    "No simétrico · pasa-bajas de fase mínima": signal.minimum_phase(_PB, half=False),
}


def clasificar(h: np.ndarray, tol: float = 1e-9):
    """Devuelve "I", "II", "III", "IV" o None si el filtro no tiene fase lineal."""
    h = np.asarray(h, dtype=float)
    if len(h) == 0 or np.allclose(h, 0):
        return None
    impar = len(h) % 2 == 1
    if np.allclose(h, h[::-1], atol=tol):
        return "I" if impar else "II"
    if np.allclose(h, -h[::-1], atol=tol):
        return "III" if impar else "IV"
    return None


def respuesta(h: np.ndarray, n: int = 1024) -> dict:
    """Magnitud (dB), fase desenrollada y retardo de grupo en ω ∈ [0, π]."""
    w, H = signal.freqz(h, worN=n)
    with warnings.catch_warnings():  # ceros sobre el círculo unitario -> retardo indefinido
        warnings.simplefilter("ignore")
        _, gd = signal.group_delay((h, [1.0]), w=w)
    return {
        "w": w,
        "mag_db": 20 * np.log10(np.abs(H) + 1e-12),
        "fase": np.unwrap(np.angle(H)),
        "retardo": gd,
    }


def ceros(h: np.ndarray) -> np.ndarray:
    """Ceros de H(z) = Σ h[n] z^{-n}."""
    h = np.trim_zeros(np.asarray(h, dtype=float), "f")
    return np.roots(h) if len(h) > 1 else np.array([])


def fase_minima(h: np.ndarray) -> np.ndarray:
    """Filtro con la misma magnitud que ``h`` pero de fase mínima (no simétrico)."""
    return signal.minimum_phase(h, half=False)
