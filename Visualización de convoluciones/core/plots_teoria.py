"""Gráficas de las páginas de teoría (origen, tipos de convolución, filtros FIR)."""

import numpy as np
from matplotlib.figure import Figure

from core import convolution as conv
from core import fir
from core.plots import COLOR_H, COLOR_X, COLOR_Y


def _stem(ax, n, v, color, marker="o"):
    ax.stem(n, v, linefmt=color, markerfmt=marker, basefmt="k-")
    ax.grid(alpha=0.3)


# ===========================================================================
# Origen de la convolución
# ===========================================================================
def superposicion_1d(x: np.ndarray, h: np.ndarray, max_filas: int = 6):
    """y = Σ_k x[k]·h[n − k]: cada muestra de x produce una copia escalada y
    desplazada de h; la salida es la suma de todas esas copias."""
    y = np.convolve(x, h)
    n = np.arange(len(y))
    activos = [k for k in range(len(x)) if x[k] != 0][:max_filas]
    fig = Figure(figsize=(9, 1.35 * (len(activos) + 2)))
    axs = fig.subplots(len(activos) + 2, 1, sharex=True)

    _stem(axs[0], np.arange(len(x)), x, COLOR_X)
    axs[0].set_title("Entrada x[k] = Σ x[k]·δ[n − k]  (suma de impulsos)", fontsize=10, loc="left")
    colores = ["tab:orange", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]
    for fila, k in enumerate(activos, start=1):
        copia = np.zeros(len(y))
        copia[k:k + len(h)] = x[k] * h
        _stem(axs[fila], n, copia, colores[(fila - 1) % len(colores)])
        axs[fila].set_title(f"x[{k}]·h[n − {k}]  =  ({x[k]:g})·h desplazada {k}", fontsize=9, loc="left")
    _stem(axs[-1], n, y, COLOR_Y)
    axs[-1].set_title("Salida y[n] = suma de todas las copias", fontsize=10, loc="left")
    axs[-1].set_xlabel("n")
    fig.tight_layout()
    return fig


def deteccion_por_correlacion(senal, plantilla, posicion_real):
    """La correlación mide el parecido entre la señal y la plantilla desplazada."""
    r = np.correlate(senal, plantilla, mode="valid")
    fig = Figure(figsize=(9, 5.2))
    axs = fig.subplots(3, 1, sharex=True)
    axs[0].plot(senal, color=COLOR_X, linewidth=0.8)
    axs[0].axvspan(posicion_real, posicion_real + len(plantilla), color=COLOR_H, alpha=0.2)
    axs[0].set_title("Señal con ruido (la zona naranja contiene la plantilla oculta)",
                     fontsize=10, loc="left")
    axs[1].plot(np.arange(len(plantilla)), plantilla, color=COLOR_H)
    axs[1].set_title("Plantilla h que buscamos", fontsize=10, loc="left")
    axs[2].plot(r, color=COLOR_Y)
    pico = int(np.argmax(r))
    axs[2].plot(pico, r[pico], "rv", markersize=10)
    axs[2].set_title(f"Correlación r[l] = Σ x[n + l]·h[n]  →  máximo en l = {pico} "
                     f"(posición real: {posicion_real})", fontsize=10, loc="left")
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[-1].set_xlabel("n  /  desplazamiento l")
    fig.tight_layout()
    return fig


# ===========================================================================
# Tipos de convolución
# ===========================================================================
def modos_lineales(x: np.ndarray, h: np.ndarray):
    """Completa, misma y válida alineadas respecto a la salida completa."""
    modos = conv.modos_lineales(x, h)
    n_full = len(modos["full"])
    inicio_same = (n_full - len(modos["same"])) // 2
    inicio_valid = len(h) - 1
    fig = Figure(figsize=(9, 5.5))
    axs = fig.subplots(4, 1, sharex=True)
    _stem(axs[0], np.arange(len(x)) + len(h) - 1, x, COLOR_X)
    axs[0].set_title(f"Entrada x  (N = {len(x)}), alineada con la salida completa",
                     fontsize=10, loc="left")
    datos = [
        ("full", 0, f"Completa ('full'): N + M − 1 = {n_full} muestras. Todo solapamiento parcial."),
        ("same", inicio_same, f"Misma ('same'): N = {len(modos['same'])} muestras, centrada."),
        ("valid", inicio_valid, f"Válida ('valid'): N − M + 1 = {len(modos['valid'])} muestras. "
                                "Sólo donde h cabe completo."),
    ]
    for ax, (modo, inicio, titulo) in zip(axs[1:], datos):
        v = modos[modo]
        _stem(ax, np.arange(len(v)) + inicio, v, COLOR_Y)
        ax.axvspan(inicio - 0.4, inicio + len(v) - 0.6, color=COLOR_Y, alpha=0.08)
        ax.set_title(titulo, fontsize=10, loc="left")
    axs[-1].set_xlabel("índice en la salida completa")
    axs[-1].set_xlim(-1, n_full)
    fig.tight_layout()
    return fig


def circular_vs_lineal(x: np.ndarray, h: np.ndarray, L: int):
    """La convolución circular de L puntos = convolución lineal "enrollada" cada L muestras."""
    y_lin = np.convolve(x, h)
    y_circ = conv.circular_1d(x, h, L)
    fig = Figure(figsize=(9, 6))
    axs = fig.subplots(3, 1)

    n = np.arange(len(y_lin))
    dentro = n < L
    axs[0].stem(n[dentro], y_lin[dentro], linefmt=COLOR_Y, markerfmt="o", basefmt="k-")
    if (~dentro).any():
        axs[0].stem(n[~dentro], y_lin[~dentro], linefmt="tab:red", markerfmt="o", basefmt="k-")
    axs[0].axvline(L - 0.5, color="tab:red", linestyle="--")
    axs[0].set_title(f"Convolución lineal (N + M − 1 = {len(y_lin)}). En rojo: lo que "
                     f"sobrepasa L = {L} y se 'enrolla' al inicio", fontsize=10, loc="left")

    periodos = 3
    xp = np.tile(np.pad(x, (0, max(0, L - len(x))))[:L] if L >= len(x) else conv.envolver(x, L), periodos)
    axs[1].stem(np.arange(len(xp)), xp, linefmt=COLOR_X, markerfmt="o", basefmt="k-")
    for p in range(1, periodos):
        axs[1].axvline(p * L - 0.5, color="gray", linestyle=":")
    axs[1].set_title(f"La DFT de {L} puntos 've' la señal como periódica (periodo L = {L})",
                     fontsize=10, loc="left")

    axs[2].stem(np.arange(L), y_circ, linefmt="tab:purple", markerfmt="D", basefmt="k-")
    lineal_L = np.pad(y_lin, (0, max(0, L - len(y_lin))))
    igual = np.allclose(y_circ, lineal_L[:L]) and np.allclose(y_lin[L:], 0)
    if L >= len(y_lin):
        motivo = "¡igual a la lineal! (L ≥ N + M − 1)"
    elif igual:
        motivo = "igual a la lineal: lo que se enrolla vale 0"
    else:
        motivo = "aliasing temporal: el inicio quedó contaminado"
    axs[2].set_title(f"Convolución circular de {L} puntos = IDFT(X·H)  →  " + motivo,
                     fontsize=10, loc="left", color="tab:green" if igual else "tab:red")
    axs[2].set_xlim(axs[0].get_xlim())
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ===========================================================================
# Filtros FIR
# ===========================================================================
def analisis_fir(h: np.ndarray):
    """Coeficientes, magnitud, fase y retardo de grupo de un filtro FIR."""
    r = fir.respuesta(h)
    tipo = fir.clasificar(h)
    m = len(h)
    w = r["w"] / np.pi
    fig = Figure(figsize=(10, 6.2))
    axs = fig.subplots(2, 2)

    ax = axs[0, 0]
    _stem(ax, np.arange(m), h, COLOR_H)
    ax.axvline((m - 1) / 2, color="k", linestyle="--", linewidth=1)
    ax.set_title(f"h[n]  (M = {m}; eje de simetría en n = {(m - 1) / 2:g})", fontsize=10)
    ax.set_xlabel("n")

    ax = axs[0, 1]
    ax.plot(w, r["mag_db"], color=COLOR_H)
    ax.set_ylim(max(-100, r["mag_db"].min() - 5), r["mag_db"].max() + 5)
    ax.set_title("Magnitud |H(ω)|", fontsize=10)
    ax.set_ylabel("dB")
    ax.set_xlabel("ω / π")
    ax.grid(alpha=0.3)

    ax = axs[1, 0]
    ax.plot(w, r["fase"], color="tab:purple", label="fase real")
    if tipo:
        ideal = -r["w"] * (m - 1) / 2 + (np.pi / 2 if tipo in ("III", "IV") else 0)
        ax.plot(w, ideal, "k--", linewidth=1, label="recta −ω(M−1)/2")
        ax.legend(fontsize=8)
    ax.set_title("Fase desenrollada (los saltos de π son ceros de A(ω))", fontsize=10)
    ax.set_ylabel("radianes")
    ax.set_xlabel("ω / π")
    ax.grid(alpha=0.3)

    ax = axs[1, 1]
    gd = np.where(np.isfinite(r["retardo"]), r["retardo"], np.nan)
    ax.plot(w, gd, color="tab:green")
    ax.axhline((m - 1) / 2, color="k", linestyle="--", linewidth=1)
    limite = max(m, 2)
    ax.set_ylim(-limite * 0.2, limite * 1.2)
    ax.set_title("Retardo de grupo (muestras)", fontsize=10)
    ax.set_xlabel("ω / π")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plano_z(h: np.ndarray):
    """Ceros del filtro en el plano z (con el círculo unitario)."""
    z = fir.ceros(h)
    fig = Figure(figsize=(3.8, 3.8))
    ax = fig.subplots()
    t = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(t), np.sin(t), "k-", linewidth=0.8)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    if len(z):
        ax.plot(z.real, z.imag, "o", markerfacecolor="none", markeredgecolor="tab:blue", markersize=8)
    for zf, etiqueta in [(1, "z = 1\n(ω = 0)"), (-1, "z = −1\n(ω = π)")]:
        if len(z) and np.min(np.abs(z - zf)) < 1e-4:
            ax.plot(zf, 0, "x", color="red", markersize=12, markeredgewidth=2)
            ax.annotate(etiqueta, (zf, 0), textcoords="offset points", xytext=(0, 12),
                        ha="center", fontsize=8, color="red")
    lim = max(1.3, np.abs(z).max() * 1.1 if len(z) else 1.3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title("Ceros en el plano z", fontsize=10)
    fig.tight_layout()
    return fig


def comparar_fase(h_lineal: np.ndarray, h_minima: np.ndarray, x: np.ndarray):
    """Mismo |H|, distinta fase: fase lineal (simétrico) vs fase mínima."""
    r_lin, r_min = fir.respuesta(h_lineal), fir.respuesta(h_minima)
    w = r_lin["w"] / np.pi
    retardo = (len(h_lineal) - 1) / 2
    y_lin = np.convolve(x, h_lineal)[:len(x)]
    y_min = np.convolve(x, h_minima)[:len(x)]

    fig = Figure(figsize=(10, 7))
    axs = fig.subplots(3, 2, gridspec_kw={"width_ratios": [1, 1.6]})
    for fila, (h, nombre, color) in enumerate([(h_lineal, "fase lineal (simétrico)", "tab:blue"),
                                              (h_minima, "fase mínima (no simétrico)", "tab:red")]):
        _stem(axs[fila, 0], np.arange(len(h)), h, color)
        axs[fila, 0].set_title(f"h: {nombre}", fontsize=10)

    ax = axs[2, 0]
    ax.plot(w, r_lin["mag_db"], "tab:blue", label="|H| fase lineal")
    ax.plot(w, r_min["mag_db"], "tab:red", linestyle="--", label="|H| fase mínima")
    ax.set_ylim(-80, 5)
    ax.set_title("¡Misma magnitud!", fontsize=10)
    ax.set_xlabel("ω / π")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axs[0, 1]
    ax.plot(w, r_lin["retardo"], "tab:blue", label="fase lineal")
    ax.plot(w, r_min["retardo"], "tab:red", label="fase mínima")
    ax.set_ylim(-2, len(h_lineal))
    ax.set_title("Retardo de grupo: constante vs. dependiente de la frecuencia", fontsize=10)
    ax.set_xlabel("ω / π")
    ax.set_ylabel("muestras")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    n = np.arange(len(x))
    ax = axs[1, 1]
    ax.plot(n, x, color="0.6", label="entrada x")
    ax.plot(n, y_lin, "tab:blue", label="salida")
    ax.plot(n + retardo, x, color="k", linestyle=":", linewidth=1, label=f"x retrasada {retardo:g}")
    ax.set_title("Fase lineal: la salida es la entrada suavizada y retrasada; "
                 "oscilaciones simétricas", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)

    ax = axs[2, 1]
    ax.plot(n, x, color="0.6", label="entrada x")
    ax.plot(n, y_min, "tab:red", label="salida")
    ax.set_title("Fase mínima: responde antes pero deforma la señal (oscilación asimétrica)",
                 fontsize=9)
    ax.set_xlabel("n")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
