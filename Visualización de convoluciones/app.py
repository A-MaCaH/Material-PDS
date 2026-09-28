"""Punto de entrada de la aplicación.

Ejecutar con:
    streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="Visualizador de convolución", page_icon="🌀", layout="wide")

paginas = {
    "Teoría": [
        st.Page("paginas/inicio.py", title="Inicio: convolución vs. correlación", icon="🏠", default=True),
        st.Page("paginas/tipos_convolucion.py", title="Origen y tipos de convolución", icon="📚"),
        st.Page("paginas/filtros_fir.py", title="Filtros FIR y simetría", icon="🧩"),
        st.Page("paginas/animaciones.py", title="Animaciones (GIF)", icon="🎞️"),
    ],
    "Laboratorios": [
        st.Page("paginas/imagenes.py", title="Convolución en imágenes", icon="🖼️"),
        st.Page("paginas/audio.py", title="Convolución en audio", icon="🔊"),
        st.Page("paginas/tiempo_real.py", title="Tiempo real (cámara y micrófono)", icon="🎥"),
    ],
}

st.navigation(paginas).run()
