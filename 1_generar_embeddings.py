"""
Script 1: Generacion y persistencia de embeddings.

Carga el corpus definido en corpus.py, genera el embedding de cada fragmento
con el modelo all-MiniLM-L6-v2 de Sentence Transformers y persiste los
resultados en disco:

    - embeddings.npy : matriz NumPy (n_fragmentos, 384) con los vectores.
    - corpus.json    : lista JSON con los fragmentos en el mismo orden.

Al final imprime estadisticas sobre tamanos y tiempos, utiles para evaluar
el coste de la fase de indexacion.
"""

import json
import os
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from corpus import CORPUS
from utils import ARCHIVO_CORPUS, ARCHIVO_EMBEDDINGS, MODELO_EMBEDDINGS


def main():
    print("=" * 70)
    print("FASE 1: GENERACION DE EMBEDDINGS")
    print("=" * 70)
    print(f"Fragmentos en el corpus: {len(CORPUS)}")
    print(f"Modelo de embeddings   : {MODELO_EMBEDDINGS}")
    print("-" * 70)

    # Carga del modelo (la primera vez descarga ~80 MB de pesos).
    print("Cargando modelo de Sentence Transformers...")
    inicio_carga = time.time()
    modelo = SentenceTransformer(MODELO_EMBEDDINGS)
    tiempo_carga = time.time() - inicio_carga
    print(f"Modelo cargado en {tiempo_carga:.2f} s")
    print("-" * 70)

    # Generacion de embeddings: el modelo procesa todo el corpus de una vez.
    print("Generando embeddings del corpus...")
    inicio_gen = time.time()
    embeddings = modelo.encode(
        CORPUS,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    tiempo_gen = time.time() - inicio_gen
    print(f"Embeddings generados en {tiempo_gen:.2f} s")
    print("-" * 70)

    # Persistencia en disco.
    np.save(ARCHIVO_EMBEDDINGS, embeddings)
    with open(ARCHIVO_CORPUS, "w", encoding="utf-8") as f:
        json.dump(CORPUS, f, ensure_ascii=False, indent=2)

    tamano_mb = os.path.getsize(ARCHIVO_EMBEDDINGS) / (1024 * 1024)

    print("Resultados:")
    print(f"  - Forma de la matriz de embeddings: {embeddings.shape}")
    print(f"  - Dimension de cada vector        : {embeddings.shape[1]}")
    print(f"  - Tiempo carga modelo             : {tiempo_carga:.2f} s")
    print(f"  - Tiempo generacion embeddings    : {tiempo_gen:.2f} s")
    print(f"  - Tamano de {ARCHIVO_EMBEDDINGS:<18}: {tamano_mb:.3f} MB")
    print(f"  - Corpus guardado en              : {ARCHIVO_CORPUS}")
    print("=" * 70)
    print("Indexacion completada. Ya puedes ejecutar los scripts 2, 3 y 4.")
    print("=" * 70)


if __name__ == "__main__":
    main()
