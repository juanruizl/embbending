"""
Funciones y constantes compartidas por todos los scripts del sistema RAG.

Centraliza:
    - El nombre del modelo de embeddings.
    - Los nombres de los ficheros persistidos (embeddings y corpus).
    - Funciones reutilizables: similitud coseno, busqueda top-k y formateo
      de fragmentos para mostrarlos en consola.
"""

import numpy as np


# Modelo de Sentence Transformers que usaremos para generar embeddings.
# Produce vectores de 384 dimensiones y es ligero (~80 MB).
MODELO_EMBEDDINGS = "all-MiniLM-L6-v2"

# Ficheros donde se persisten los embeddings y el corpus, de forma que los
# scripts de busqueda, visualizacion y RAG no tengan que regenerarlos.
ARCHIVO_EMBEDDINGS = "embeddings.npy"
ARCHIVO_CORPUS = "corpus.json"


def similitud_coseno(vec1, vec2):
    """
    Calcula la similitud coseno entre dos vectores.

    Devuelve un float en el rango [-1, 1]:
        -  1  -> vectores con la misma direccion (maxima similitud)
        -  0  -> vectores ortogonales (sin relacion semantica)
        - -1  -> vectores opuestos
    """
    return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))


def buscar_top_k(embedding_consulta, embeddings_corpus, corpus, k=3):
    """
    Devuelve los k fragmentos del corpus mas similares a la consulta.

    Parametros
    ----------
    embedding_consulta : np.ndarray
        Vector que representa la pregunta del usuario.
    embeddings_corpus : np.ndarray
        Matriz (n, d) con los embeddings del corpus.
    corpus : list[str]
        Lista de fragmentos de texto en el mismo orden que los embeddings.
    k : int
        Numero de resultados a devolver.

    Devuelve
    --------
    list[tuple[int, float, str]]
        Lista de tuplas (indice, similitud, texto) ordenada por similitud
        descendente.
    """
    similitudes = [
        (i, similitud_coseno(embedding_consulta, emb), corpus[i])
        for i, emb in enumerate(embeddings_corpus)
    ]
    similitudes.sort(key=lambda x: x[1], reverse=True)
    return similitudes[:k]


def formato_chunk(texto, max_chars=80):
    """
    Trunca un texto a max_chars caracteres anadiendo '...' si excede el limite.

    Util para mostrar previews de fragmentos largos en consola sin que la
    salida resulte ilegible.
    """
    if len(texto) <= max_chars:
        return texto
    return texto[: max_chars - 3].rstrip() + "..."
