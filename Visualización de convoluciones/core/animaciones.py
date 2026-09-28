"""Generación de animaciones GIF de la convolución y la correlación.

Cada cuadro se dibuja con matplotlib, se convierte a imagen con Pillow y
al final se guardan todos como un GIF animado (se devuelven los bytes,
listos para ``st.image`` o para descargar y usar en una presentación).
"""

import io

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from core import convolution as conv
from core import plots

DPI = 72


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _a_imagen(fig: Figure) -> Image.Image:
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


def _gif(cuadros: list, duraciones: list) -> bytes:
    paleta = [c.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for c in cuadros]
    buffer = io.BytesIO()
    paleta[0].save(buffer, format="GIF", save_all=True, append_images=paleta[1:],
                   duration=duraciones, loop=0, disposal=2)
    return buffer.getvalue()


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0")


def dibujar_celdas(ax, m: np.ndarray, cmap: str = "coolwarm", vmin=None, vmax=None,
                   angulo: float = 0.0, mascara=None, texto: bool = True, tam: int = 10):
    """Dibuja una matriz como cuadrícula de celdas con su valor.

    ``angulo`` gira toda la cuadrícula alrededor de su centro (para animar
    la rotación de 180° del kernel). ``mascara`` indica qué celdas se
    muestran (las demás se dejan en blanco).
    """
    alto, ancho = m.shape
    if vmax is None:
        vmax = max(np.nanmax(np.abs(m)), 1e-12)
    if vmin is None:
        vmin = -vmax
    mapa, norma = matplotlib.colormaps[cmap], Normalize(vmin, vmax)
    cy, cx = (alto - 1) / 2, (ancho - 1) / 2
    t = np.deg2rad(angulo)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    def girar(px, py):
        dx, dy = rot @ np.array([px - cx, py - cy])
        return cx + dx, cy + dy

    poligonos, colores = [], []
    for i in range(alto):
        for j in range(ancho):
            visible = mascara is None or mascara[i, j]
            color = mapa(norma(m[i, j])) if visible else (1, 1, 1, 1)
            poligonos.append([girar(j + a, i + b) for a, b in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])
            colores.append(color)
            if texto and visible:
                r, g, b, _ = color
                oscuro = 0.299 * r + 0.587 * g + 0.114 * b < 0.45
                ax.text(*girar(j, i), _fmt(m[i, j]), ha="center", va="center", fontsize=tam,
                        color="white" if oscuro else "black")
    # Una sola colección de polígonos es mucho más rápida que un parche por celda.
    ax.add_collection(PolyCollection(poligonos, facecolors=colores, edgecolors="0.6",
                                     linewidths=0.6, zorder=0))
    margen =0.5 + 0.21 * max(alto, ancho) * abs(np.sin(2 * t))  # espacio extra al girar
    ax.set_xlim(-margen, ancho - 1 + margen)
    ax.set_ylim(alto - 1 + margen, -margen)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------
# Rotación del kernel 2D
# ---------------------------------------------------------------------------
def figura_volteo(k: np.ndarray):
    """Girar 180° = voltear izquierda↔derecha y después arriba↔abajo."""
    fig = Figure(figsize=(9, 3.2))
    axs = fig.subplots(1, 3)
    pasos = [(k, "h[m, n]  (original)"),
             (np.fliplr(k), "1) voltear horizontal: h[m, −n]"),
             (np.flip(k), "2) voltear vertical: h[−m, −n]")]
    for ax, (m, titulo) in zip(axs, pasos):
        dibujar_celdas(ax, m, vmin=-np.abs(k).max(), vmax=np.abs(k).max(), tam=12)
        ax.set_title(titulo, fontsize=10)
    fig.tight_layout()
    return fig



def gif_rotacion(k: np.ndarray, ms: int = 90) -> bytes:
    """El kernel gira 180°: así se obtiene el kernel "volteado" de la convolución."""
    angulos = list(range(0, 181, 10))
    cuadros, duraciones = [], []
    for a in angulos:
        fig = Figure(figsize=(3.4, 3.6), dpi=DPI)
        ax = fig.subplots()
        dibujar_celdas(ax, k, angulo=a, tam=12)
        titulo = "h[m, n]" if a == 0 else ("h[−m, −n]  (girado 180°)" if a == 180 else f"girando… {a}°")
        ax.set_title(titulo, fontsize=12)
        cuadros.append(_a_imagen(fig))
        duraciones.append(1500 if a in (0, 180) else ms)
    return _gif(cuadros, duraciones)


# ---------------------------------------------------------------------------
# 1D
# ---------------------------------------------------------------------------
def gif_1d(x: np.ndarray, h: np.ndarray, operacion: str = "Convolución", ms: int = 700) -> bytes:
    """Una imagen por cada muestra de salida n = 0 … N + M − 2."""
    y = conv.aplicar_1d(x, h, operacion)
    cuadros = []
    for n in range(len(y)):
        paso = conv.paso_1d(x, h, n, operacion)
        fig = plots.laboratorio_1d(x, h, y, n, paso, operacion)
        fig.set_dpi(DPI)
        fig.set_size_inches(8, 6.2)
        fig.suptitle(f"{operacion} 1D", fontsize=13, fontweight="bold")
        fig.tight_layout()
        cuadros.append(_a_imagen(fig))
    return _gif(cuadros, [ms] * (len(cuadros) - 1) + [2000])


# ---------------------------------------------------------------------------
# 2D
# ---------------------------------------------------------------------------
def gif_2d(x: np.ndarray, k: np.ndarray, operacion: str = "Convolución", paso: int = 1,
           relleno: int | None = None, dilatacion: int = 1, ms: int = 450,
           mostrar_rotacion: bool = True) -> tuple[bytes, np.ndarray]:
    """Anima el deslizamiento del kernel sobre una imagen pequeña.

    Devuelve (bytes del GIF, matriz de salida). ``relleno=None`` usa el
    relleno "misma" (la salida mide lo mismo que la entrada si paso = 1).
    """
    kh, kw = k.shape
    ke = conv.kernel_efectivo(k, operacion)
    if relleno is None:
        ph, pw = dilatacion * (kh - 1) // 2, dilatacion * (kw - 1) // 2
    else:
        ph = pw = relleno
    relleno = ((ph, ph), (pw, pw))
    xp = np.pad(x, relleno)
    y = conv.convolucion_2d_cnn(x, k, operacion, paso, relleno, dilatacion)
    oh, ow = y.shape
    vx = max(np.abs(x).max(), 1e-12)
    vk = max(np.abs(k).max(), 1e-12)
    vy = max(np.abs(y).max(), 1e-12)
    anchos = [xp.shape[1], max(kw, 3), ow]
    fig_size = (min(14, 2.2 + 0.62 * sum(anchos)), 1.4 + 0.62 * max(xp.shape[0], kh))

    cuadros, duraciones = [], []

    # Introducción: en la convolución, primero se gira el kernel 180°.
    if operacion == "Convolución" and mostrar_rotacion:
        for a in range(0, 181, 20):
            fig = Figure(figsize=fig_size, dpi=DPI)
            axs = fig.subplots(1, 3, gridspec_kw={"width_ratios": anchos})
            dibujar_celdas(axs[0], xp, "Blues", 0, vx, tam=9)
            dibujar_celdas(axs[1], k, vmin=-vk, vmax=vk, angulo=a, tam=10)
            dibujar_celdas(axs[2], np.zeros_like(y), "PuOr", -vy, vy, mascara=np.zeros(y.shape, bool))
            axs[0].set_title("Entrada x (con relleno)", fontsize=10)
            axs[1].set_title("Paso 1: girar h 180°", fontsize=10, color="tab:orange")
            axs[2].set_title("Salida y", fontsize=10)
            fig.suptitle("Convolución 2D", fontsize=13, fontweight="bold")
            fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.08)
            cuadros.append(_a_imagen(fig))
            duraciones.append(1200 if a in (0, 180) else 120)

    calculado = np.zeros(y.shape, bool)
    for i in range(oh):
        for j in range(ow):
            calculado[i, j] = True
            filas = i * paso + dilatacion * np.arange(kh)
            cols = j * paso + dilatacion * np.arange(kw)

            fig = Figure(figsize=fig_size, dpi=DPI)
            axs = fig.subplots(1, 3, gridspec_kw={"width_ratios": anchos})
            dibujar_celdas(axs[0], xp, "Blues", 0, vx, tam=9)
            if ph or pw:
                axs[0].add_patch(Rectangle((pw - .5, ph - .5), x.shape[1], x.shape[0],
                                           fill=False, edgecolor="k", linestyle="--", linewidth=1))
            for a, fi in enumerate(filas):
                for b, cj in enumerate(cols):
                    axs[0].add_patch(Rectangle((cj - .5, fi - .5), 1, 1, fill=False,
                                               edgecolor="tab:orange", linewidth=2.5))
                    axs[0].text(cj + .45, fi + .45, _fmt(ke[a, b]), ha="right", va="bottom",
                                fontsize=7, color="tab:red", fontweight="bold",
                                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
            dibujar_celdas(axs[1], ke, vmin=-vk, vmax=vk, tam=10)
            dibujar_celdas(axs[2], y, "PuOr", -vy, vy, mascara=calculado, tam=9)
            axs[2].add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor="red", linewidth=3))

            axs[0].set_title("Entrada x (con relleno)", fontsize=10)
            axs[1].set_title("h girado 180°" if operacion == "Convolución" else "h (sin girar)",
                             fontsize=10, color="tab:orange")
            axs[2].set_title(f"y[{i}, {j}] = Σ x·h = {_fmt(y[i, j])}", fontsize=10, color="red")
            extra = []
            if paso > 1:
                extra.append(f"paso = {paso}")
            if dilatacion > 1:
                extra.append(f"dilatación = {dilatacion}")
            fig.suptitle(f"{operacion} 2D" + (f"  ({', '.join(extra)})" if extra else ""),
                         fontsize=13, fontweight="bold")
            fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.08)
            cuadros.append(_a_imagen(fig))
            duraciones.append(ms)
    duraciones[-1] = 2500
    return _gif(cuadros, duraciones), y


# ---------------------------------------------------------------------------
# GIFs fijos de la página de inicio (se guardan en assets/gifs)
# ---------------------------------------------------------------------------
X_INICIO_1D = np.array([0.0, 1, 2, 3, 0])
H_INICIO_1D = np.array([1.0, 0.5, 0.25])
X_INICIO_2D = np.array([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 0, 0],
                        [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=float)
H_INICIO_2D = np.arange(1, 10, dtype=float).reshape(3, 3)

GIFS_INICIO = {
    "convolucion_1d": lambda: gif_1d(X_INICIO_1D, H_INICIO_1D, "Convolución"),
    "correlacion_1d": lambda: gif_1d(X_INICIO_1D, H_INICIO_1D, "Correlación"),
    "rotacion_kernel": lambda: gif_rotacion(H_INICIO_2D),
    "convolucion_2d": lambda: gif_2d(X_INICIO_2D, H_INICIO_2D, "Convolución")[0],
    "correlacion_2d": lambda: gif_2d(X_INICIO_2D, H_INICIO_2D, "Correlación")[0],
}


# ---------------------------------------------------------------------------
# Imágenes y kernels pequeños para las animaciones
# ---------------------------------------------------------------------------
IMAGENES_PEQUENAS = {
    "Barra vertical (5×5)": np.array([[0, 0, 1, 0, 0]] * 5, dtype=float),
    "Esquina (5×5)": np.array([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 0, 0],
                               [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=float),
    "Impulso (5×5)": np.pad([[1.0]], 2),
    "Rampa (5×5)": np.tile(np.arange(5, dtype=float), (5, 1)),
    "Números 1–16 (4×4)": np.arange(1, 17, dtype=float).reshape(4, 4),
    "Tablero (6×6)": (np.indices((6, 6)).sum(axis=0) % 2).astype(float),
}

KERNELS_PEQUENOS = {
    "Asimétrico 1…9 (3×3)": np.arange(1, 10, dtype=float).reshape(3, 3),
    "Sobel X (3×3)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float),
    "Relieve (3×3)": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=float),
    "Forma de L (3×3)": np.array([[1, 0, 0], [1, 0, 0], [1, 1, 1]], dtype=float),
    "Promedio (3×3)": np.ones((3, 3)) / 9,
    "Laplaciano (3×3)": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float),
    "Diferencia [1 −1] (1×2)": np.array([[1.0, -1.0]]),
}
