"""Procesadores de cuadros para el modo en tiempo real (streamlit-webrtc).

``streamlit-webrtc`` llama a estos objetos desde otro hilo cada vez que
llega un cuadro de la cámara (~30 por segundo) o un bloque de audio del
micrófono (~20 ms). La interfaz de Streamlit sólo actualiza su
configuración; por eso cada clase protege su estado con un ``Lock``.
"""

import threading
from math import gcd

import numpy as np
from scipy import signal

from core import convolution as conv

PESOS_LUMINANCIA = np.array([0.2125, 0.7154, 0.0721])


# ===========================================================================
# Video
# ===========================================================================
class FiltroVideo:
    """Aplica un kernel 2D a cada cuadro de la cámara."""

    def __init__(self):
        self._lock = threading.Lock()
        self.kernel = np.ones((1, 1))
        self.operacion = "Convolución"
        self.borde = "Espejo"
        self.visual = conv.METODOS_VISUALIZACION[0]
        self.gris = False
        self.reduccion = 2        # procesa 1 de cada `reduccion` píxeles por lado
        self.espejo = True        # efecto "selfie"
        self.lado_a_lado = True
        self.ultimo = None        # (entrada, salida) del último cuadro, para capturas

    def configurar(self, **opciones):
        with self._lock:
            for nombre, valor in opciones.items():
                setattr(self, nombre, valor)

    def procesar(self, rgb: np.ndarray) -> np.ndarray:
        """``rgb``: arreglo uint8 (H, W, 3). Devuelve uint8 (H', W', 3)."""
        with self._lock:
            kernel, operacion, borde = self.kernel, self.operacion, self.borde
            visual, gris, r = self.visual, self.gris, self.reduccion
            espejo, lado_a_lado = self.espejo, self.lado_a_lado

        x = rgb[::r, ::r].astype(np.float32) / 255
        if espejo:
            x = x[:, ::-1]
        if gris:
            x = x @ PESOS_LUMINANCIA.astype(np.float32)
        y = conv.para_mostrar(conv.aplicar_2d_rapido(x, kernel, operacion, borde), visual)
        self.ultimo = (x, y)

        salida = np.hstack([x, y]) if lado_a_lado else y
        if salida.ndim == 2:
            salida = np.repeat(salida[:, :, None], 3, axis=2)
        return (np.clip(salida, 0, 1) * 255).astype(np.uint8)

    def __call__(self, frame):
        import av
        rgb = frame.to_ndarray(format="rgb24")
        return av.VideoFrame.from_ndarray(self.procesar(rgb), format="rgb24")


# ===========================================================================
# Audio
# ===========================================================================
class FiltroAudio:
    """Convolución por bloques en tiempo real: *overlap-add particionado uniforme*.

    Idea básica (overlap-add): cada bloque x_b de B muestras se convoluciona con
    h y da B + M − 1 muestras; se emiten las primeras B sumándoles la "cola"
    que sobró del bloque anterior. El resultado es idéntico a convolucionar
    la señal completa de una vez.

    Con kernels largos (un eco de varios segundos = cientos de miles de
    coeficientes) hacer una FFT de tamaño M en cada bloque de 20 ms es
    demasiado lento. Por eso h se parte en P trozos de B muestras,
    h = h_0 | h_1 | ... | h_{P-1}, y se precalcula la FFT de cada trozo (H_p).
    Como el trozo h_p está retrasado p bloques, en el bloque k:

        Y_k = Σ_p  X_{k-p} · H_p        (FFTs de tamaño 2B)

    Se guardan las FFT de los últimos P bloques de entrada (una "línea de
    retardo en frecuencia"), así cada bloque sólo cuesta una FFT, una IFFT
    y P productos, en lugar de FFTs del tamaño del kernel completo.
    """

    MAX_GRABACION_S = 60

    def __init__(self):
        self._lock = threading.Lock()
        self._h_base = np.array([1.0])
        self._sr_base = 48000
        self._clave = None         # (sr, B) con la que se precalcularon las particiones
        self.mezcla = 1.0          # 0 = sólo original, 1 = sólo procesado
        self.ganancia = 1.0
        self.grabando = False
        self._grab_x, self._grab_y = [], []
        self.sr_grabacion = None

    # ----------------------------------------------------------- configuración
    def configurar_kernel(self, h: np.ndarray, sr: int):
        with self._lock:
            if len(h) == len(self._h_base) and sr == self._sr_base and np.array_equal(h, self._h_base):
                return
            self._h_base, self._sr_base = np.asarray(h, dtype=float), sr
            self._clave = None  # otro kernel: se recalculan las particiones

    def configurar(self, **opciones):
        with self._lock:
            for nombre, valor in opciones.items():
                setattr(self, nombre, valor)

    def _kernel(self, sr: int) -> np.ndarray:
        """El kernel a la frecuencia de muestreo del micrófono."""
        h = self._h_base
        if sr != self._sr_base:  # se diseñó para otra frecuencia de muestreo
            g = gcd(sr, self._sr_base)
            h = signal.resample_poly(h, sr // g, self._sr_base // g)
        return h

    def _preparar(self, sr: int, b: int):
        """Parte el kernel en trozos de ``b`` muestras y calcula sus FFT."""
        h = self._kernel(sr)
        p = int(np.ceil(len(h) / b))
        trozos = np.zeros((p, 2 * b))
        trozos[:, :b] = np.pad(h, (0, p * b - len(h))).reshape(p, b)
        self._H = np.fft.rfft(trozos, axis=1)           # (P, B + 1)
        self._X = np.zeros_like(self._H)                 # FFT de los últimos P bloques
        self._pos = 0                                    # posición en el búfer circular
        self._solape = np.zeros(b)                       # "cola" para el siguiente bloque
        self._clave = (sr, b)

    # ----------------------------------------------------------- procesamiento
    def procesar_bloque(self, x: np.ndarray, sr: int) -> np.ndarray:
        """Procesa un bloque mono (float) y devuelve otro de la misma longitud."""
        with self._lock:
            b = len(x)
            if self._clave != (sr, b):
                self._preparar(sr, b)
            # Guarda la FFT del bloque actual en el búfer circular.
            pos = self._pos = (self._pos + 1) % len(self._H)
            self._X[pos] = np.fft.rfft(x, 2 * b)
            # Y = Σ_p X_{k-p}·H_p: el bloque de hace p pasos está en la ranura pos − p.
            Y = np.einsum("ij,ij->j", self._X[pos::-1], self._H[:pos + 1])
            if pos + 1 < len(self._H):
                Y += np.einsum("ij,ij->j", self._X[:pos:-1], self._H[pos + 1:])
            y = np.fft.irfft(Y, 2 * b)
            salida = y[:b] + self._solape   # solapar y sumar
            self._solape = y[b:]
            salida = self.ganancia * ((1 - self.mezcla) * x + self.mezcla * salida)
            if self.grabando:
                self.sr_grabacion = sr
                if sum(map(len, self._grab_x)) < self.MAX_GRABACION_S * sr:
                    self._grab_x.append(x.copy())
                    self._grab_y.append(salida.copy())
        return salida

    def grabacion(self):
        """Devuelve (entrada, salida, sr) de lo grabado, o None si no hay nada."""
        with self._lock:
            if not self._grab_x:
                return None
            return np.concatenate(self._grab_x), np.concatenate(self._grab_y), self.sr_grabacion

    def borrar_grabacion(self):
        with self._lock:
            self._grab_x, self._grab_y = [], []

    def __call__(self, frame):
        import av
        datos = frame.to_ndarray()
        canales = len(frame.layout.channels)
        if frame.format.is_planar:
            muestras = datos.reshape(canales, -1)
        else:
            muestras = datos.reshape(-1, canales).T
        if np.issubdtype(muestras.dtype, np.integer):
            escala = float(np.iinfo(muestras.dtype).max) + 1
            muestras = muestras.astype(np.float64) / escala
        mono = muestras.mean(axis=0)

        y = self.procesar_bloque(mono, frame.sample_rate)

        y16 = (np.clip(y, -1, 1) * 32767).astype(np.int16)
        empaquetado = np.repeat(y16[:, None], canales, axis=1).reshape(1, -1)
        nuevo = av.AudioFrame.from_ndarray(empaquetado, format="s16", layout=frame.layout.name)
        nuevo.sample_rate = frame.sample_rate
        nuevo.pts = frame.pts
        if frame.time_base is not None:
            nuevo.time_base = frame.time_base
        return nuevo
