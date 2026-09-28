"""Gráficas auxiliares con matplotlib."""

import numpy as np
from matplotlib.figure import Figure
from scipy import fft, signal


def matriz_anotada(m: np.ndarray, titulo: str = "", cmap: str = "coolwarm",
                   decimales: int = 2, simetrica: bool = True):
    """Dibuja una matriz pequeña como mapa de calor con el valor en cada celda."""
    alto, ancho = m.shape
    lado = max(2.2, 0.55 * max(alto, ancho))
    fig = Figure(figsize=(lado, lado))
    ax = fig.subplots()
    if simetrica:
        v = max(abs(m.min()), abs(m.max()), 1e-12)
        im = ax.imshow(m, cmap=cmap, vmin=-v, vmax=v)
    else:
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=max(1.0, m.max()))
    if max(alto, ancho) <= 11:
        tam = 9 if max(alto, ancho) <= 5 else 7
        for i in range(alto):
            for j in range(ancho):
                # Texto blanco sobre celdas oscuras y negro sobre claras.
                r, g, b, _ = im.cmap(im.norm(m[i, j]))
                oscuro = 0.299 * r + 0.587 * g + 0.114 * b < 0.5
                ax.text(j, i, f"{m[i, j]:.{decimales}f}", ha="center", va="center",
                        fontsize=tam, color="white" if oscuro else "black")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(titulo, fontsize=10)
    fig.tight_layout()
    return fig


def superficie_kernel(k: np.ndarray, titulo: str = "Kernel en 3D"):
    """Vista 3D del kernel (útil para ver la forma del gaussiano, etc.)."""
    alto, ancho = k.shape
    xx, yy = np.meshgrid(np.arange(ancho) - ancho // 2, np.arange(alto) - alto // 2)
    fig = Figure(figsize=(3.5, 3))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(xx, yy, k, cmap="coolwarm", edgecolor="k", linewidth=0.3)
    ax.set_title(titulo, fontsize=10)
    fig.tight_layout()
    return fig


# ===========================================================================
# Fourier 2D
# ===========================================================================
_EXTENSION_F = (-0.5, 0.5, 0.5, -0.5)  # frecuencia normalizada (ciclos/píxel)


def _ejes_frecuencia(ax, titulo):
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel("fx (ciclos/píxel)", fontsize=8)
    ax.set_ylabel("fy (ciclos/píxel)", fontsize=8)
    ax.tick_params(labelsize=7)


def respuesta_frecuencia_2d(h: np.ndarray, n: int = 128):
    """|H(fx, fy)| del kernel: qué frecuencias espaciales deja pasar."""
    H = np.abs(np.fft.fftshift(np.fft.fft2(h, s=(n, n))))
    fig = Figure(figsize=(3.6, 3))
    ax = fig.subplots()
    im = ax.imshow(H, cmap="viridis", extent=_EXTENSION_F)
    fig.colorbar(im, ax=ax, fraction=0.046, label="ganancia |H|")
    _ejes_frecuencia(ax, "|H(fx, fy)|")
    fig.tight_layout()
    return fig


def espectros_2d(x: np.ndarray, h: np.ndarray, y: np.ndarray):
    """Magnitud de la FFT 2D de la imagen, el kernel, su producto y el resultado.

    Teorema de convolución: Y = X · H. La igualdad es exacta con borde
    periódico (convolución circular); con otros bordes es aproximada.
    """
    X = np.fft.fftshift(np.fft.fft2(x))
    H = np.fft.fftshift(np.fft.fft2(h, s=x.shape))
    Y = np.fft.fftshift(np.fft.fft2(y))
    log = lambda A: np.log10(1 + np.abs(A))
    vmax = max(log(X).max(), log(Y).max())

    fig = Figure(figsize=(9, 8))
    axs = fig.subplots(2, 2)
    paneles = [
        (axs[0, 0], log(X), "log |X|  (imagen de entrada)", "magma", vmax),
        (axs[0, 1], np.abs(H), "|H|  (kernel, ganancia lineal)", "viridis", None),
        (axs[1, 0], log(np.abs(X) * np.abs(H)), "log |X|·|H|  (predicción)", "magma", vmax),
        (axs[1, 1], log(Y), "log |Y|  (FFT del resultado)", "magma", vmax),
    ]
    for ax, datos, titulo, cmap, vm in paneles:
        im = ax.imshow(datos, cmap=cmap, extent=_EXTENSION_F, vmin=0 if vm else None, vmax=vm)
        fig.colorbar(im, ax=ax, fraction=0.046)
        _ejes_frecuencia(ax, titulo)
    fig.tight_layout()
    return fig


# ===========================================================================
# Audio (1D)
# ===========================================================================
COLOR_X, COLOR_H, COLOR_Y = "tab:blue", "tab:orange", "tab:green"


def _dibujar_onda(ax, x: np.ndarray, sr: int, color: str, max_puntos: int = 4000):
    """Dibuja una señal larga como envolvente mín/máx (rápido y fiel)."""
    if len(x) <= max_puntos:
        ax.plot(np.arange(len(x)) / sr, x, color=color, linewidth=0.8)
        return
    bloque = int(np.ceil(len(x) / max_puntos))
    relleno = np.pad(x, (0, bloque * max_puntos - len(x)), mode="edge")
    trozos = relleno.reshape(max_puntos, bloque)
    t = np.arange(max_puntos) * bloque / sr
    ax.fill_between(t, trozos.min(axis=1), trozos.max(axis=1), color=color, linewidth=0.3)


def formas_de_onda(senales: list, sr: int):
    """``senales``: lista de (título, arreglo, color). Comparten el eje de tiempo."""
    fig = Figure(figsize=(9, 1.8 * len(senales)))
    axs = fig.subplots(len(senales), 1, sharex=True, squeeze=False)[:, 0]
    for ax, (titulo, x, color) in zip(axs, senales):
        _dibujar_onda(ax, x, sr, color)
        ax.set_title(titulo, fontsize=10, loc="left")
        ax.grid(alpha=0.3)
    axs[-1].set_xlabel("Tiempo (s)")
    fig.tight_layout()
    return fig


def kernel_1d(h: np.ndarray, sr: int):
    """Respuesta al impulso h[n] y su respuesta en frecuencia |H(f)|."""
    fig = Figure(figsize=(9, 2.6))
    ax_t, ax_f = fig.subplots(1, 2)
    t_ms = np.arange(len(h)) / sr * 1000
    if len(h) <= 100:
        ax_t.stem(t_ms, h, linefmt=COLOR_H, markerfmt="o", basefmt="k-")
    else:
        _dibujar_onda(ax_t, h, sr / 1000, COLOR_H)
    ax_t.set_title(f"Respuesta al impulso h[n]  ({len(h)} coeficientes)", fontsize=10)
    ax_t.set_xlabel("Tiempo (ms)")
    ax_t.grid(alpha=0.3)

    f, H = signal.freqz(h, worN=4096, fs=sr)
    ax_f.plot(f, 20 * np.log10(np.abs(H) + 1e-9), color=COLOR_H)
    ax_f.set_title("Respuesta en frecuencia |H(f)|", fontsize=10)
    ax_f.set_xlabel("Frecuencia (Hz)")
    ax_f.set_ylabel("dB")
    ax_f.set_ylim(bottom=max(-80, ax_f.get_ylim()[0]))
    ax_f.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def _espectro_db(x: np.ndarray, nfft: int, puntos: int = 1500):
    """Magnitud en dB de la FFT, reducida a ``puntos`` tomando el máximo por bloque."""
    mag = np.abs(np.fft.rfft(x, nfft))
    bloque = max(1, len(mag) // puntos)
    usable = (len(mag) // bloque) * bloque
    mag = mag[:usable].reshape(-1, bloque).max(axis=1)
    return 20 * np.log10(mag + 1e-9), bloque


def espectros(x: np.ndarray, h: np.ndarray, y: np.ndarray, sr: int, log: bool = False):
    """|X(f)|, |H(f)| y |Y(f)|: la convolución en el tiempo es un producto en frecuencia."""
    nfft = fft.next_fast_len(len(x) + len(h) - 1)
    fig = Figure(figsize=(9, 5))
    axs = fig.subplots(3, 1, sharex=True)
    for ax, (titulo, s, color) in zip(axs, [("|X(f)|  entrada", x, COLOR_X),
                                            ("|H(f)|  kernel", h, COLOR_H),
                                            ("|Y(f)| = |X(f)|·|H(f)|  salida", y, COLOR_Y)]):
        db, bloque = _espectro_db(s, nfft)
        f = np.arange(len(db)) * bloque * sr / nfft
        ax.plot(f, db, color=color, linewidth=0.8)
        ax.set_title(titulo, fontsize=10, loc="left")
        ax.set_ylabel("dB")
        ax.set_ylim(db.max() - 90, db.max() + 5)
        ax.grid(alpha=0.3)
        if log:
            ax.set_xscale("log")
            ax.set_xlim(20, sr / 2)
    axs[-1].set_xlabel("Frecuencia (Hz)")
    fig.tight_layout()
    return fig


def espectrogramas(senales: list, sr: int):
    """Espectrograma de cada señal (tiempo vs frecuencia)."""
    fig = Figure(figsize=(9, 2.2 * len(senales)))
    axs = fig.subplots(len(senales), 1, sharex=True, squeeze=False)[:, 0]
    for ax, (titulo, x) in zip(axs, senales):
        with np.errstate(divide="ignore"):  # silencios -> log10(0)
            ax.specgram(x, NFFT=1024, Fs=sr, noverlap=768, cmap="magma", vmin=-120)
        ax.set_title(titulo, fontsize=10, loc="left")
        ax.set_ylabel("Hz")
    axs[-1].set_xlabel("Tiempo (s)")
    fig.tight_layout()
    return fig


def laboratorio_1d(x: np.ndarray, h: np.ndarray, y: np.ndarray, n: int, paso: dict,
                   operacion: str):
    """Visualiza el "deslizamiento" del kernel sobre x para calcular y[n]."""
    m = len(h)
    k_min, k_max = -(m - 1), len(x) + m - 1
    fig = Figure(figsize=(9, 7))
    axs = fig.subplots(4, 1, sharex=True)

    k = np.arange(len(x))
    axs[0].stem(k, x, linefmt=COLOR_X, markerfmt="o", basefmt="k-")
    axs[0].set_title("Entrada x[k]", fontsize=10, loc="left")

    etiqueta = "h[n − k]  (kernel volteado y desplazado)" if operacion == "Convolución" \
        else "h[k − n + M − 1]  (kernel desplazado, sin voltear)"
    axs[1].stem(paso["posiciones"], paso["kernel"], linefmt=COLOR_H, markerfmt="s", basefmt="k-")
    axs[1].set_title(etiqueta, fontsize=10, loc="left")

    prod = np.zeros(len(x))
    for kk, a, b in paso["terminos"]:
        prod[kk] = a * b
    axs[2].stem(k, prod, linefmt="tab:purple", markerfmt="D", basefmt="k-")
    axs[2].set_title(f"Producto elemento a elemento  →  suma = {paso['suma']:.3f}",
                     fontsize=10, loc="left")

    ny = np.arange(len(y))
    axs[3].stem(ny[:n + 1], y[:n + 1], linefmt=COLOR_Y, markerfmt="o", basefmt="k-")
    if n + 1 < len(y):
        axs[3].plot(ny[n + 1:], y[n + 1:], "o", color="lightgray")
    axs[3].plot([n], [y[n]], "o", color="red", markersize=10, fillstyle="none", markeredgewidth=2)
    axs[3].set_title(f"Salida y[n]  (en rojo: y[{n}])", fontsize=10, loc="left")
    axs[3].set_xlabel("k  /  n")

    for ax in axs:
        ax.axvspan(paso["posiciones"][0] - 0.4, paso["posiciones"][-1] + 0.4,
                   color=COLOR_H, alpha=0.08)
        ax.grid(alpha=0.3)
        ax.set_xlim(k_min - 0.5, k_max + 0.5)
    fig.tight_layout()
    return fig
