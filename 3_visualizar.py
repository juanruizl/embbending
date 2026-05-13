"""
Script 3: Visualizacion 2D de los embeddings con t-SNE.

Proyecta los vectores de 384 dimensiones a un plano 2D usando t-SNE y los
representa con matplotlib. Cada punto se colorea segun la categoria
tematica a la que pertenece (en funcion de su indice en el corpus), lo que
permite comprobar visualmente que los embeddings agrupan fragmentos
semanticamente similares.

El resultado se guarda en 'visualizacion_embeddings.png' antes de abrirse
en una ventana interactiva.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

from utils import ARCHIVO_CORPUS, ARCHIVO_EMBEDDINGS, formato_chunk


# Rangos de indices -> (nombre de categoria, color de matplotlib).
# Coinciden con el orden definido en corpus.py.
CATEGORIAS = [
    (0, 8, "Estructuras de Datos", "tab:blue"),
    (8, 16, "Algoritmos", "tab:orange"),
    (16, 24, "Python", "tab:green"),
    (24, None, "IA / RAG", "tab:red"),
]

ARCHIVO_IMAGEN = "visualizacion_embeddings.png"


def asignar_categoria(indice, total):
    """Devuelve (nombre_categoria, color) segun el rango de indice.

    El parametro 'total' se conserva por compatibilidad con la firma pedida
    aunque, dado que los rangos son fijos, no es necesario para el calculo.
    """
    del total  # no se usa, pero mantenemos la firma solicitada
    for inicio, fin, nombre, color in CATEGORIAS:
        if indice >= inicio and (fin is None or indice < fin):
            return nombre, color
    # Fallback teorico: no deberia alcanzarse con el corpus definido.
    return "Desconocida", "tab:gray"


def cargar_datos():
    try:
        embeddings = np.load(ARCHIVO_EMBEDDINGS)
        with open(ARCHIVO_CORPUS, "r", encoding="utf-8") as f:
            corpus = json.load(f)
    except FileNotFoundError as err:
        print(f"ERROR: no se encuentra el fichero '{err.filename}'.")
        print("Ejecuta primero: python 1_generar_embeddings.py")
        sys.exit(1)
    return embeddings, corpus


def main():
    print("=" * 70)
    print("FASE 3: VISUALIZACION DE EMBEDDINGS CON t-SNE")
    print("=" * 70)

    embeddings, corpus = cargar_datos()
    n = len(corpus)
    print(f"Fragmentos a proyectar: {n}")
    print(f"Dimension original    : {embeddings.shape[1]}")
    print("-" * 70)

    # perplexity debe ser estrictamente menor que el numero de muestras.
    # min(10, n - 1) cubre tanto corpus pequenos como el de 33 fragmentos.
    perplexity = min(10, n - 1)
    print(f"Aplicando t-SNE con perplexity={perplexity}, init='pca'...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=42,
    )
    embeddings_2d = tsne.fit_transform(embeddings)
    print("Proyeccion 2D calculada.")
    print("-" * 70)

    # Asignacion de categorias y colores.
    categorias = [asignar_categoria(i, n) for i in range(n)]

    fig, ax = plt.subplots(figsize=(14, 9))

    # Pintamos los puntos agrupados por categoria, anadiendo solo una entrada
    # a la leyenda por grupo (sin duplicados).
    leyenda_anadida = set()
    for i, (x, y) in enumerate(embeddings_2d):
        nombre_cat, color = categorias[i]
        label = nombre_cat if nombre_cat not in leyenda_anadida else None
        ax.scatter(
            x,
            y,
            s=80,
            alpha=0.8,
            color=color,
            edgecolors="black",
            label=label,
        )
        leyenda_anadida.add(nombre_cat)

        # Etiqueta de texto truncada junto al punto.
        ax.text(
            x,
            y,
            "  " + formato_chunk(corpus[i], max_chars=35),
            fontsize=8,
            verticalalignment="center",
        )

    ax.set_title(
        "Visualizacion 2D de embeddings (t-SNE) por categoria tematica",
        fontsize=14,
    )
    ax.set_xlabel("Componente t-SNE 1")
    ax.set_ylabel("Componente t-SNE 2")
    ax.legend(loc="best", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    # Guardamos antes de show() para que la imagen quede en disco aunque el
    # usuario cierre la ventana sin guardarla manualmente.
    fig.savefig(ARCHIVO_IMAGEN, dpi=150)
    print(f"Imagen guardada en: {ARCHIVO_IMAGEN}")
    print("Abriendo ventana interactiva (cierrala para terminar)...")
    print("=" * 70)
    plt.show()


if __name__ == "__main__":
    main()
