"""
Script 2: Busqueda por similitud (solo retrieval, sin LLM).

Carga los embeddings y el corpus persistidos por el script 1 y ofrece un
bucle interactivo en el que el usuario introduce preguntas y obtiene los
cinco fragmentos mas similares semanticamente, con su similitud coseno y un
preview truncado.

Es la base del componente de RETRIEVAL del sistema RAG: aqui se valida que
el modelo de embeddings es capaz de recuperar el contexto adecuado antes de
pasarselo a un LLM.
"""

import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

from utils import (
    ARCHIVO_CORPUS,
    ARCHIVO_EMBEDDINGS,
    MODELO_EMBEDDINGS,
    buscar_top_k,
    formato_chunk,
)


COMANDOS_SALIDA = {"salir", "exit", "quit"}


def cargar_datos():
    """Carga embeddings y corpus desde disco, abortando con mensaje claro
    si los ficheros aun no existen."""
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
    print("FASE 2: BUSQUEDA POR SIMILITUD (RETRIEVAL)")
    print("=" * 70)

    embeddings, corpus = cargar_datos()
    print(f"Embeddings cargados: {embeddings.shape}")
    print(f"Fragmentos en corpus: {len(corpus)}")
    print("-" * 70)

    print(f"Cargando modelo {MODELO_EMBEDDINGS}...")
    modelo = SentenceTransformer(MODELO_EMBEDDINGS)
    print("Modelo listo.")
    print("=" * 70)
    print("Escribe una pregunta. Comandos: 'salir', 'exit' o 'quit' para terminar.")
    print("=" * 70)

    while True:
        try:
            pregunta = input("\nPregunta > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo...")
            break

        if not pregunta:
            # Entrada vacia: pedimos de nuevo sin romper.
            continue

        if pregunta.lower() in COMANDOS_SALIDA:
            print("Hasta luego.")
            break

        # Codificamos la pregunta en el mismo espacio vectorial.
        embedding_pregunta = modelo.encode(pregunta, convert_to_numpy=True)

        # Top-5 resultados ordenados por similitud descendente.
        resultados = buscar_top_k(embedding_pregunta, embeddings, corpus, k=5)

        print("-" * 70)
        print(f"Top {len(resultados)} fragmentos mas similares:")
        for puesto, (indice, similitud, texto) in enumerate(resultados, start=1):
            preview = formato_chunk(texto, max_chars=80)
            print(f"  {puesto}. [sim={similitud:.4f}] (idx={indice:>2}) {preview}")
        print("-" * 70)


if __name__ == "__main__":
    main()
