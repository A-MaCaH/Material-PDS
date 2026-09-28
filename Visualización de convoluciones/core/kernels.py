"""Catálogo de kernels (filtros) predefinidos.

Cada kernel 2D se construye con una función que recibe el tamaño (impar)
y devuelve un arreglo ``numpy`` de ``tamaño x tamaño``. Algunos kernels
clásicos (Sobel, Prewitt, Laplaciano...) sólo tienen sentido en 3x3; para
tamaños mayores se centran dentro de una matriz de ceros.

Los kernels 1D (audio) se construyen a partir de parámetros físicos
(frecuencia de corte, retardo en ms...) y de la frecuencia de muestreo.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _centrar(k3: np.ndarray, n: int) -> np.ndarray:
    """Coloca un kernel pequeño en el centro de una matriz n x n de ceros."""
    k = np.zeros((n, n))
    m = k3.shape[0]
    o = (n - m) // 2
    k[o:o + m, o:o + m] = k3
    return k


def gaussiano_2d(n: int, sigma: float | None = None) -> np.ndarray:
    """Kernel gaussiano normalizado (suma = 1)."""
    if sigma is None:
        sigma = n / 5
    ax = np.arange(n) - n // 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return k / k.sum()


def identidad(n: int) -> np.ndarray:
    k = np.zeros((n, n))
    k[n // 2, n // 2] = 1
    return k


def promedio(n: int) -> np.ndarray:
    return np.ones((n, n)) / (n * n)


def realce(n: int) -> np.ndarray:
    """Sharpen: 2·identidad − promedio (resalta los detalles)."""
    return 2 * identidad(n) - promedio(n)


def movimiento(n: int) -> np.ndarray:
    """Desenfoque de movimiento en diagonal."""
    return np.eye(n) / n


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
SOBEL_Y = SOBEL_X.T.copy()
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float)
LAPLACIANO = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
LAPLACIANO_8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=float)
REALZADO = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=float)  # emboss


# ---------------------------------------------------------------------------
# Catálogo: nombre -> (función(n) -> kernel, descripción)
# ---------------------------------------------------------------------------
KERNELS_2D = {
    "Identidad": (identidad, "Deja la imagen igual: un 1 en el centro."),
    "Promedio (caja)": (promedio, "Desenfoque: cada píxel es el promedio de sus vecinos."),
    "Gaussiano": (gaussiano_2d, "Desenfoque suave: los vecinos cercanos pesan más."),
    "Realce (sharpen)": (realce, "Resalta detalles: 2·identidad − promedio."),
    "Movimiento": (movimiento, "Simula el desenfoque de una cámara que se movió en diagonal."),
    "Sobel X": (lambda n: _centrar(SOBEL_X, n), "Detecta bordes verticales (derivada horizontal)."),
    "Sobel Y": (lambda n: _centrar(SOBEL_Y, n), "Detecta bordes horizontales (derivada vertical)."),
    "Prewitt X": (lambda n: _centrar(PREWITT_X, n), "Como Sobel X pero sin ponderar la fila central."),
    "Laplaciano (4 vecinos)": (lambda n: _centrar(LAPLACIANO, n), "Segunda derivada: bordes en todas direcciones."),
    "Laplaciano (8 vecinos)": (lambda n: _centrar(LAPLACIANO_8, n), "Laplaciano que incluye diagonales."),
    "Relieve (emboss)": (lambda n: _centrar(REALZADO, n), "Da efecto de relieve 3D."),
    "Personalizado (ceros)": (lambda n: np.zeros((n, n)), "Empieza en ceros y escribe tus propios valores."),
}


def kernel_2d(nombre: str, n: int) -> np.ndarray:
    """Devuelve el kernel ``nombre`` de tamaño ``n x n``."""
    funcion, _ = KERNELS_2D[nombre]
    return np.asarray(funcion(n), dtype=float)


# ===========================================================================
# Kernels 1D (audio)
# ===========================================================================
@dataclass
class Parametro:
    """Describe un control deslizante de la interfaz."""
    nombre: str
    etiqueta: str
    minimo: float
    maximo: float
    defecto: float
    paso: float


def _impar(n: float) -> int:
    n = int(n)
    return n if n % 2 else n + 1


def k1_identidad(sr):
    return np.array([1.0])


def k1_promedio(sr, n):
    n = int(n)
    return np.ones(n) / n


def k1_pasabajas(sr, fc, taps):
    return signal.firwin(_impar(taps), fc, fs=sr)


def k1_pasaaltas(sr, fc, taps):
    return signal.firwin(_impar(taps), fc, pass_zero=False, fs=sr)


def k1_pasabanda(sr, f1, f2, taps):
    f1, f2 = min(f1, f2), max(f1, f2) + 1
    return signal.firwin(_impar(taps), [f1, f2], pass_zero=False, fs=sr)


def k1_eco(sr, retardo_ms, atenuacion, repeticiones):
    """Impulso directo + copias retrasadas y atenuadas: h = δ[n] + a·δ[n-D] + a²·δ[n-2D] ..."""
    d = max(1, int(sr * retardo_ms / 1000))
    rep = int(repeticiones)
    h = np.zeros(d * rep + 1)
    for i in range(rep + 1):
        h[i * d] = atenuacion ** i
    return h


def k1_reverb(sr, t60, mezcla):
    """Reverberación sintética: ruido que decae exponencialmente (60 dB en t60 s)."""
    n = max(2, int(sr * t60))
    t = np.arange(n) / sr
    ruido = np.random.default_rng(0).standard_normal(n)
    cola = ruido * np.exp(-6.908 * t / t60)  # ln(1000) = 6.908 -> -60 dB
    cola *= mezcla / np.sqrt(np.sum(cola**2))
    cola[0] = 1.0  # sonido directo
    return cola


def k1_derivada(sr):
    return np.array([1.0, -1.0])


_TAPS = Parametro("taps", "Número de coeficientes", 11, 1001, 201, 10)

KERNELS_1D = {
    "Identidad (impulso)": (k1_identidad, "h[n] = δ[n]: la salida es igual a la entrada.", []),
    "Promedio móvil": (k1_promedio, "Promedia N muestras: pasa-bajas muy simple.",
                       [Parametro("n", "N (muestras)", 2, 200, 10, 1)]),
    "Pasa-bajas (FIR)": (k1_pasabajas, "Deja pasar las frecuencias graves, atenúa las agudas "
                         "(sinc con ventana de Hamming).",
                         [Parametro("fc", "Frecuencia de corte (Hz)", 50, 8000, 800, 50), _TAPS]),
    "Pasa-altas (FIR)": (k1_pasaaltas, "Deja pasar las frecuencias agudas, atenúa las graves.",
                         [Parametro("fc", "Frecuencia de corte (Hz)", 50, 8000, 1500, 50), _TAPS]),
    "Pasa-banda (FIR)": (k1_pasabanda, "Deja pasar sólo una banda (p. ej. 300-3400 Hz ≈ teléfono).",
                         [Parametro("f1", "Frecuencia inferior (Hz)", 50, 8000, 300, 50),
                          Parametro("f2", "Frecuencia superior (Hz)", 100, 9000, 3400, 50), _TAPS]),
    "Eco": (k1_eco, "El sonido original más copias retrasadas y cada vez más débiles. "
                    "En frecuencia es un *filtro peine*: picos cada 1/retardo Hz "
                    "(con 300 ms, cada 3.3 Hz; por eso |H(f)| se ve como un bloque).",
            [Parametro("retardo_ms", "Retardo (ms)", 20, 1000, 300, 10),
             Parametro("atenuacion", "Atenuación de cada eco", 0.05, 0.95, 0.5, 0.05),
             Parametro("repeticiones", "Número de ecos", 1, 10, 3, 1)]),
    "Reverberación sintética": (k1_reverb, "Ruido que decae exponencialmente: simula una sala.",
                                [Parametro("t60", "Tiempo de reverberación T60 (s)", 0.1, 4.0, 1.2, 0.1),
                                 Parametro("mezcla", "Nivel de reverberación", 0.1, 3.0, 1.0, 0.1)]),
    "Derivada (diferencia)": (k1_derivada, "h = [1, −1]: resalta cambios rápidos (pasa-altas).", []),
}


def kernel_1d(nombre: str, sr: int, **params) -> np.ndarray:
    """Construye el kernel 1D ``nombre`` para la frecuencia de muestreo ``sr``."""
    funcion, _, especificacion = KERNELS_1D[nombre]
    valores = {p.nombre: params.get(p.nombre, p.defecto) for p in especificacion}
    return np.asarray(funcion(sr, **valores), dtype=float)
