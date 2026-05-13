"""
Script 4: Sistema RAG completo (Retrieval + Augmentation + Generation).

Combina los embeddings persistidos con un LLM local servido por Ollama
(por defecto llama3.2:3b) para responder preguntas a partir del corpus:

    1. RETRIEVAL    : codifica la pregunta y recupera los top-k fragmentos
                      mas similares con similitud coseno.
    2. AUGMENTATION : construye un prompt que incluye explicitamente esos
                      fragmentos como contexto.
    3. GENERATION   : invoca al LLM via la libreria 'ollama' para producir
                      una respuesta fundamentada en ese contexto.

Requiere que Ollama este corriendo en local (ollama serve) y que el modelo
indicado en MODELO_LLM este descargado (ollama pull llama3.2:3b).
"""

import json
import sys
import time

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import ollama
except ImportError:
    print("ERROR: el paquete 'ollama' no esta instalado.")
    print("Instalalo con: pip install ollama")
    sys.exit(1)

from utils import (
    ARCHIVO_CORPUS,
    ARCHIVO_EMBEDDINGS,
    MODELO_EMBEDDINGS,
    buscar_top_k,
    formato_chunk,
)


# Modelo de LLM que servira la respuesta final. Debe estar descargado en
# Ollama (ollama pull llama3.2:3b).
MODELO_LLM = "llama3.2:3b"

COMANDOS_SALIDA = {"salir", "exit", "quit"}

PROMPT_SISTEMA = (
    "Eres un asistente experto en estructuras de datos, algoritmos, "
    "Python e inteligencia artificial. Respondes en espanol de forma "
    "clara, tecnica y concisa.\n\n"
    "Tu tarea es responder a la pregunta del usuario basandote "
    "EXCLUSIVAMENTE en el contexto proporcionado, que contiene "
    "fragmentos numerados extraidos de un corpus.\n\n"
    "Reglas estrictas:\n"
    "1. No inventes datos ni utilices conocimiento ajeno al contexto.\n"
    "2. Si la informacion necesaria no esta en el contexto, responde "
    "exactamente: 'No tengo informacion suficiente en el contexto para "
    "responder a esto.'\n"
    "3. Cuando uses informacion de un fragmento, puedes referenciarlo "
    "como [Fragmento N].\n"
    "4. No repitas literalmente todo el contexto: sintetiza una respuesta."
)


def construir_prompt(pregunta, fragmentos):
    """
    Construye el mensaje de usuario que se envia al LLM.

    'fragmentos' es la lista devuelta por buscar_top_k:
    [(indice, similitud, texto), ...].
    """
    bloques_contexto = []
    for n, (_, _, texto) in enumerate(fragmentos, start=1):
        bloques_contexto.append(f"[Fragmento {n}]\n{texto}")
    contexto = "\n\n".join(bloques_contexto)

    return (
        "Contexto recuperado del corpus:\n"
        "----------------------------------\n"
        f"{contexto}\n"
        "----------------------------------\n\n"
        f"Pregunta del usuario: {pregunta}\n\n"
        "Responde unicamente en base al contexto anterior."
    )


def responder_con_rag(pregunta, modelo_emb, embeddings, corpus, k=3, verbose=True):
    """
    Ejecuta el pipeline RAG completo para una pregunta.

    Devuelve una tupla (respuesta, fragmentos) donde:
        - respuesta  : str generada por el LLM.
        - fragmentos : lista [(indice, similitud, texto), ...] recuperados.
    """
    # 1) RETRIEVAL: codificamos la pregunta y buscamos los top-k.
    embedding_pregunta = modelo_emb.encode(pregunta, convert_to_numpy=True)
    fragmentos = buscar_top_k(embedding_pregunta, embeddings, corpus, k=k)

    if verbose:
        print("-" * 70)
        print(f"Fragmentos recuperados (top-{k}):")
        for n, (indice, similitud, texto) in enumerate(fragmentos, start=1):
            preview = formato_chunk(texto, max_chars=80)
            print(f"  [Fragmento {n}] sim={similitud:.4f} idx={indice:>2} -> {preview}")
        print("-" * 70)

    # 2) AUGMENTATION: construimos el prompt con el contexto.
    prompt_usuario = construir_prompt(pregunta, fragmentos)

    # 3) GENERATION: llamamos al LLM via Ollama.
    if verbose:
        print(f"Generando respuesta con {MODELO_LLM}...")
    inicio = time.time()
    respuesta_ollama = ollama.chat(
        model=MODELO_LLM,
        messages=[
            {"role": "system", "content": PROMPT_SISTEMA},
            {"role": "user", "content": prompt_usuario},
        ],
    )
    tiempo_generacion = time.time() - inicio

    # La estructura de la respuesta de ollama.chat es:
    # {"message": {"role": "assistant", "content": "..."}, ...}
    respuesta = respuesta_ollama["message"]["content"].strip()

    if verbose:
        print(f"Tiempo de generacion: {tiempo_generacion:.2f} s")
        print("-" * 70)
        print("Respuesta del LLM:")
        print(respuesta)
        print("-" * 70)

    return respuesta, fragmentos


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


def verificar_ollama():
    """Comprueba que el servicio Ollama responde antes de entrar al bucle."""
    try:
        ollama.list()
    except Exception as err:  # noqa: BLE001 - queremos capturar cualquier fallo de red
        print("ERROR: no se ha podido conectar con Ollama.")
        print(f"Detalle tecnico: {err}")
        print("")
        print("Pasos para solucionarlo:")
        print("  1. Instala Ollama si no lo tienes: https://ollama.com/download")
        print("  2. Arranca el servicio en una terminal:  ollama serve")
        print(f"  3. Descarga el modelo:                  ollama pull {MODELO_LLM}")
        print("")
        sys.exit(1)


def main():
    print("=" * 70)
    print("FASE 4: SISTEMA RAG COMPLETO (Retrieval + Generation)")
    print("=" * 70)

    embeddings, corpus = cargar_datos()
    print(f"Embeddings cargados: {embeddings.shape}")
    print(f"Fragmentos en corpus: {len(corpus)}")
    print("-" * 70)

    print("Verificando conexion con Ollama...")
    verificar_ollama()
    print(f"Ollama OK. Modelo LLM a utilizar: {MODELO_LLM}")
    print("-" * 70)

    print(f"Cargando modelo de embeddings {MODELO_EMBEDDINGS}...")
    modelo_emb = SentenceTransformer(MODELO_EMBEDDINGS)
    print("Modelo de embeddings listo.")
    print("=" * 70)
    print("Sistema RAG listo. Comandos: 'salir', 'exit' o 'quit' para terminar.")
    print("=" * 70)

    while True:
        try:
            pregunta = input("\nPregunta > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo...")
            break

        if not pregunta:
            continue
        if pregunta.lower() in COMANDOS_SALIDA:
            print("Hasta luego.")
            break

        try:
            responder_con_rag(
                pregunta,
                modelo_emb=modelo_emb,
                embeddings=embeddings,
                corpus=corpus,
                k=3,
                verbose=True,
            )
        except Exception as err:  # noqa: BLE001
            print(f"ERROR durante la generacion: {err}")
            print("Comprueba que Ollama sigue corriendo y el modelo esta disponible.")


if __name__ == "__main__":
    main()
