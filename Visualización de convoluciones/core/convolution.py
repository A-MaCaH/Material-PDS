"""Operaciones de convolución y correlación.

Convolución 2D discreta (salida del mismo tamaño que la entrada):

    y[i, j] = Σ_m Σ_n  x[i - m, j - n] · h[m, n]

Correlación 2D:

    y[i, j] = Σ_m Σ_n  x[i + m, j + n] · h[m, n]

La única diferencia práctica es que la convolución *voltea* el kernel
180° antes de deslizarlo sobre la imagen. Si el kernel es simétrico
(promedio, gaussiano, laplaciano) ambas operaciones dan el mismo resultado.
"""

import numpy as np
from scipy import ndimage, signal

OPERACIONES = ("Convolución", "Correlación")

# Nombre en la interfaz -> (modo de scipy.signal, modo de numpy.pad)
BORDES = {
    "Ceros": ("fill", "constant"),
    "Espejo": ("symm", "symmetric"),
    "Periódico": ("wrap", "wrap"),
}


def kernel_efectivo(kernel: np.ndarray, operacion: str) -> np.ndarray:
    """Kernel que realmente se desliza sobre la imagen (volteado si es convolución)."""
    return np.flip(kernel) if operacion == "Convolución" else kernel


def aplicar_2d(imagen: np.ndarray, kernel: np.ndarray,
               operacion: str = "Convolución", borde: str = "Ceros") -> np.ndarray:
    """Aplica el kernel a una imagen en escala de grises (H, W) o color (H, W, C).

    Usa ``scipy.signal`` (implementación rápida). El resultado tiene el mismo
    tamaño que la entrada (``mode='same'``).
    """
    modo_scipy, _ = BORDES[borde]
    funcion = signal.convolve2d if operacion == "Convolución" else signal.correlate2d
    if imagen.ndim == 2:
        return funcion(imagen, kernel, mode="same", boundary=modo_scipy)
    canales = [funcion(imagen[..., c], kernel, mode="same", boundary=modo_scipy)
               for c in range(imagen.shape[2])]
    return np.stack(canales, axis=-1)


def tamano_salida(entrada: int, kernel: int, relleno: int, paso: int) -> int:
    """o = ⌊(i + 2p − k) / s⌋ + 1"""
    return (entrada + 2 * relleno - kernel) // paso + 1


def aplicar_2d_relleno_paso(imagen: np.ndarray, kernel: np.ndarray, operacion: str = "Convolución",
                            borde: str = "Ceros", relleno: tuple[int, int] | None = None,
                            paso: int = 1) -> np.ndarray:
    """Convolución 2D con relleno (padding) y paso (stride) explícitos.

    1. Se rellena la imagen con ``relleno = (p_filas, p_columnas)`` píxeles por lado
       (con ceros, espejo o periódico según ``borde``).
    2. Se calcula la convolución *válida* (sólo donde el kernel cabe completo).
    3. Se toma una de cada ``paso`` posiciones en cada eje.

    Con relleno = (k − 1)/2 y paso = 1 equivale a ``aplicar_2d`` (salida del mismo tamaño).
    """
    kh, kw = kernel.shape
    ph, pw = (kh // 2, kw // 2) if relleno is None else relleno
    _, modo_pad = BORDES[borde]
    pads = [(ph, ph), (pw, pw)] + [(0, 0)] * (imagen.ndim - 2)
    x = np.pad(imagen, pads, mode=modo_pad)
    funcion = signal.convolve2d if operacion == "Convolución" else signal.correlate2d
    if imagen.ndim == 2:
        y = funcion(x, kernel, mode="valid")
    else:
        y = np.stack([funcion(x[..., c], kernel, mode="valid") for c in range(x.shape[2])], axis=-1)
    return y[::paso, ::paso]


_MODOS_NDIMAGE ={"Ceros": "constant", "Espejo": "reflect", "Periódico": "wrap"}


def aplicar_2d_rapido(imagen: np.ndarray, kernel: np.ndarray,
                      operacion: str = "Convolución", borde: str = "Ceros") -> np.ndarray:
    """Igual que ``aplicar_2d`` pero optimizada para video en tiempo real.

    Procesa todos los canales a la vez; usa ``scipy.ndimage`` para kernels
    pequeños y la FFT (``fftconvolve``) para kernels grandes.
    """
    k = kernel if imagen.ndim == 2 else kernel[:, :, None]
    if kernel.size <= 49:
        funcion = ndimage.convolve if operacion == "Convolución" else ndimage.correlate
        return funcion(imagen, k, mode=_MODOS_NDIMAGE[borde], cval=0.0)
    kh, kw = kernel.shape
    relleno = [(kh // 2, kh // 2), (kw // 2, kw // 2)] + [(0, 0)] * (imagen.ndim - 2)
    x = np.pad(imagen, relleno, mode=BORDES[borde][1])
    k = k if operacion == "Convolución" else np.flip(k, axis=(0, 1))
    return signal.fftconvolve(x, k, mode="valid", axes=(0, 1))


def aplicar_2d_manual(imagen: np.ndarray, kernel: np.ndarray,
                      operacion: str = "Convolución", borde: str = "Ceros") -> np.ndarray:
    """Versión didáctica, escrita "a mano" con NumPy (sólo escala de grises).

    Recorre las posiciones del kernel y acumula la imagen desplazada
    multiplicada por cada coeficiente. Es equivalente a ``aplicar_2d``.
    """
    k = kernel_efectivo(kernel, operacion)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    _, modo_pad = BORDES[borde]
    x = np.pad(imagen, ((ph, ph), (pw, pw)), mode=modo_pad)
    salida = np.zeros_like(imagen, dtype=float)
    alto, ancho = imagen.shape
    for m in range(kh):
        for n in range(kw):
            salida += k[m, n] * x[m:m + alto, n:n + ancho]
    return salida


def detalle_pixel(imagen: np.ndarray, kernel: np.ndarray, fila: int, col: int,
                  operacion: str = "Convolución", borde: str = "Ceros",
                  relleno: tuple[int, int] | None = None, paso: int = 1) -> dict:
    """Desglosa el cálculo de un solo píxel de salida (imagen en grises).

    Devuelve la vecindad de la imagen, el kernel efectivo, el producto
    elemento a elemento y la suma (valor del píxel de salida). La vecindad
    de y[i, j] empieza en la posición (i·paso, j·paso) de la imagen rellenada.
    """
    k = kernel_efectivo(kernel, operacion)
    kh, kw = k.shape
    ph, pw = (kh // 2, kw // 2) if relleno is None else relleno
    _, modo_pad = BORDES[borde]
    x = np.pad(imagen, ((ph, ph), (pw, pw)), mode=modo_pad)
    f0, c0 = fila * paso, col * paso
    vecindad = x[f0:f0 + kh, c0:c0 + kw]
    producto = vecindad * k
    return {
        "vecindad": vecindad,
        "kernel": k,
        "producto": producto,
        "suma": float(producto.sum()),
    }


def para_mostrar(resultado: np.ndarray, metodo: str) -> np.ndarray:
    """Lleva el resultado al rango [0, 1] para poder dibujarlo.

    Los filtros de bordes producen valores negativos o mayores que 1,
    así que hay que decidir cómo visualizarlos.
    """
    if metodo == "Recortar a [0, 1]":
        return np.clip(resultado, 0, 1)
    if metodo == "Valor absoluto":
        return np.clip(np.abs(resultado), 0, 1)
    # Normalizar min-max
    minimo, maximo = resultado.min(), resultado.max()
    if maximo - minimo < 1e-12:
        return np.zeros_like(resultado)
    return (resultado - minimo) / (maximo - minimo)


METODOS_VISUALIZACION = ("Recortar a [0, 1]", "Valor absoluto", "Normalizar min-max")


# ===========================================================================
# 1D (audio)
# ===========================================================================
MODOS_1D = ("Completa (N + M − 1)", "Misma duración que x")


def aplicar_1d(x: np.ndarray, h: np.ndarray, operacion: str = "Convolución",
               modo: str = MODOS_1D[0]) -> np.ndarray:
    """Convolución (o correlación) 1D usando la FFT (rápida para kernels largos).

    * Completa: la salida mide N + M − 1 muestras, así se escucha la "cola"
      de un eco o una reverberación.
    * Misma duración: se conservan las primeras N muestras (sistema causal).
    """
    # fftconvolve ya voltea el kernel; para la correlación hay que "des-voltearlo".
    h = h if operacion == "Convolución" else np.flip(h)
    y = signal.fftconvolve(x, h, mode="full")
    if modo == MODOS_1D[1]:
        y = y[:len(x)]
    return y


def modos_lineales(x: np.ndarray, h: np.ndarray) -> dict:
    """Convolución lineal en sus tres variantes clásicas.

    * completa: N + M − 1 muestras (todas las posiciones con algún solapamiento)
    * misma:    N muestras, centrada respecto a la completa
    * válida:   N − M + 1 muestras (sólo donde el kernel cabe completo)
    """
    return {modo: np.convolve(x, h, mode=modo) for modo in ("full", "same", "valid")}


def envolver(v: np.ndarray, L: int) -> np.ndarray:
    """Suma los trozos de longitud L de ``v`` (extensión periódica / aliasing temporal)."""
    relleno = -len(v) % L
    return np.pad(v, (0, relleno)).reshape(-1, L).sum(axis=0)


def circular_1d(x: np.ndarray, h: np.ndarray, L: int) -> np.ndarray:
    """Convolución circular de longitud L:  y[n] = Σ_k x[k] · h[(n − k) mod L].

    Es lo que se obtiene al multiplicar DFTs de L puntos: IDFT(X[k]·H[k]).
    """
    X = np.fft.fft(envolver(x, L))
    H = np.fft.fft(envolver(h, L))
    return np.real(np.fft.ifft(X * H))


def convolucion_2d_cnn(x: np.ndarray, k: np.ndarray, operacion: str = "Correlación",
                       paso: int = 1, relleno=0, dilatacion: int = 1) -> np.ndarray:
    """Convolución 2D al estilo de las redes neuronales (relleno con ceros).

    Tamaño de salida:  o = ⌊(i + 2p − d·(k − 1) − 1) / s⌋ + 1

    ``relleno`` es un entero o ((arriba, abajo), (izquierda, derecha)).
    """
    ke = kernel_efectivo(k, operacion)
    kh, kw = k.shape
    xp = np.pad(x, relleno)
    eh, ew = dilatacion * (kh - 1) + 1, dilatacion * (kw - 1) + 1
    oh = (xp.shape[0] - eh) // paso + 1
    ow = (xp.shape[1] - ew) // paso + 1
    y = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            filas = i * paso + dilatacion * np.arange(kh)
            cols = j * paso + dilatacion * np.arange(kw)
            y[i, j] = np.sum(xp[np.ix_(filas, cols)] * ke)
    return y


def paso_1d(x: np.ndarray, h: np.ndarray, n: int, operacion: str = "Convolución") -> dict:
    """Desglosa el cálculo de y[n] para la salida completa.

    En ambos casos el kernel efectivo (volteado si es convolución) queda
    colocado sobre las posiciones k = n − M + 1, ..., n de la señal x:

        convolución:  y[n] = Σ_k x[k] · h[n − k]
        correlación:  y[n] = Σ_k x[k] · h[k − n + M − 1]
    """
    ke = kernel_efectivo(h, operacion)
    m = len(h)
    posiciones = np.arange(m) + n - m + 1
    dentro = (posiciones >= 0) & (posiciones < len(x))
    terminos = [(int(k), float(x[k]), float(v)) for k, v, d in zip(posiciones, ke, dentro) if d]
    return {
        "posiciones": posiciones,
        "kernel": ke,
        "terminos": terminos,  # (k, x[k], coeficiente del kernel)
        "suma": float(sum(a * b for _, a, b in terminos)),
    }
