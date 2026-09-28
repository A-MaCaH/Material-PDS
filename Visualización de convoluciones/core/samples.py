"""Imágenes de ejemplo (scikit-image) y señales sintéticas didácticas."""

import numpy as np
from skimage import color, data, transform, util

# Imágenes incluidas con scikit-image (no requieren descarga).
IMAGENES_SKIMAGE = {
    "Camarógrafo (camera)": data.camera,
    "Astronauta (astronaut)": data.astronaut,
    "Gato (chelsea)": data.chelsea,
    "Café (coffee)": data.coffee,
    "Monedas (coins)": data.coins,
    "Luna (moon)": data.moon,
    "Texto (text)": data.text,
    "Tablero (checkerboard)": data.checkerboard,
}


def impulso(n: int = 64) -> np.ndarray:
    """Un solo píxel blanco: al convolucionarlo aparece el propio kernel
    (la *respuesta al impulso*)."""
    img = np.zeros((n, n))
    img[n // 2, n // 2] = 1.0
    return img


def cuadrado(n: int = 128) -> np.ndarray:
    """Cuadrado blanco sobre fondo negro: ideal para ver bordes."""
    img = np.zeros((n, n))
    img[n // 4:3 * n // 4, n // 4:3 * n // 4] = 1.0
    return img


def circulos(n: int = 256) -> np.ndarray:
    """Anillos concéntricos con frecuencia creciente (útil para ver desenfoques)."""
    ax = np.linspace(-1, 1, n)
    xx, yy = np.meshgrid(ax, ax)
    r = np.sqrt(xx**2 + yy**2)
    return 0.5 + 0.5 * np.cos(40 * r**2)


IMAGENES_SINTETICAS = {
    "Impulso (un píxel)": impulso,
    "Cuadrado": cuadrado,
    "Anillos (chirp 2D)": circulos,
}


def cargar_imagen(nombre: str) -> np.ndarray:
    """Devuelve la imagen como flotantes en [0, 1]."""
    if nombre in IMAGENES_SKIMAGE:
        return util.img_as_float(IMAGENES_SKIMAGE[nombre]())
    return IMAGENES_SINTETICAS[nombre]()


def preparar_imagen(img: np.ndarray, gris: bool, lado_max: int) -> np.ndarray:
    """Quita el canal alfa, convierte a gris (opcional) y reduce el tamaño."""
    img = util.img_as_float(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = color.rgba2rgb(img)
    if gris and img.ndim == 3:
        img = color.rgb2gray(img)
    lado = max(img.shape[:2])
    if lado > lado_max:
        escala = lado_max / lado
        img = transform.rescale(img, escala, anti_aliasing=True,
                                channel_axis=2 if img.ndim == 3 else None)
    return img
