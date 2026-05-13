# Sistema RAG sobre Estructuras de Datos, Algoritmos, Python e IA

Practica de la asignatura **Estructura de Datos y Algoritmos** que implementa
un sistema RAG (Retrieval-Augmented Generation) completo en Python:

1. **Indexacion**: se generan embeddings de un corpus de ~33 fragmentos con
   `sentence-transformers` (`all-MiniLM-L6-v2`, 384 dimensiones).
2. **Retrieval**: se buscan los fragmentos mas similares a una pregunta del
   usuario mediante similitud coseno.
3. **Visualizacion**: se proyectan los embeddings a 2D con t-SNE para ver
   los clusters tematicos.
4. **Generation**: un LLM local servido por **Ollama** responde a la
   pregunta usando exclusivamente el contexto recuperado.

## Estructura del proyecto

```
.
├── corpus.py                  # Corpus de ~33 fragmentos (4 categorias)
├── utils.py                   # Constantes y funciones compartidas
├── 1_generar_embeddings.py    # Indexacion: genera embeddings.npy y corpus.json
├── 2_buscar_similitud.py      # Retrieval interactivo (solo similitud)
├── 3_visualizar.py            # t-SNE + matplotlib con clustering por categoria
├── 4_rag_completo.py          # Pipeline RAG completo con LLM via Ollama
└── README.md                  # Este fichero
```

## Requisitos

- **Python 3.10+**
- Un entorno virtual con las dependencias instaladas (ver mas abajo).
- **Ollama** instalado y corriendo en local, con el modelo `llama3.2:3b`
  descargado.

### 1. Instalar Ollama en Linux

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Tras instalarlo, lanza el servicio (en una terminal aparte que dejaras abierta):

```bash
ollama serve
```

Descarga el modelo (solo la primera vez, ~2 GB):

```bash
ollama pull llama3.2:3b
```

### 2. Instalar dependencias de Python

Con el `venv` ya activado:

```bash
pip install sentence-transformers numpy scikit-learn matplotlib ollama
```

## Orden de ejecucion

```bash
# 1) Genera los embeddings del corpus (necesario antes que los demas)
python 1_generar_embeddings.py

# 2) Modo retrieval interactivo: muestra los top-5 fragmentos por similitud
python 2_buscar_similitud.py

# 3) Visualizacion 2D con t-SNE (guarda visualizacion_embeddings.png)
python 3_visualizar.py

# 4) RAG completo: recupera contexto + responde con el LLM local
python 4_rag_completo.py
```

En todos los scripts interactivos puedes salir con `salir`, `exit` o `quit`.

## Preguntas de ejemplo para probar el RAG

1. **"¿Que complejidad tiene la busqueda binaria y que requisito tiene?"**
   — Debe recuperar el fragmento sobre busqueda binaria y responder O(log n)
   con el requisito de array ordenado.
2. **"Explicame que diferencia hay entre una pila y una cola."**
   — Debe recuperar los fragmentos de pila (LIFO) y cola (FIFO) y compararlos.
3. **"¿Por que RAG reduce las alucinaciones del LLM?"**
   — Debe combinar los fragmentos de alucinaciones y RAG.
4. **"¿Que ventajas tiene un arbol AVL frente a un BST normal?"**
   — Debe juntar los fragmentos de BST y AVL para justificar el O(log n)
   garantizado.
5. **"¿Cual es la capital de Francia?"**
   — Pregunta fuera del corpus. El sistema debe responder
   *"No tengo informacion suficiente en el contexto para responder a esto"*,
   demostrando que el LLM se cine al contexto y no inventa.

## Notas

- Los embeddings se persisten en `embeddings.npy` y el corpus en
  `corpus.json` tras ejecutar el script 1, asi que los scripts 2, 3 y 4
  arrancan rapido sin tener que recalcular.
- El modelo de LLM se puede cambiar editando la constante `MODELO_LLM` en
  `4_rag_completo.py` (cualquier modelo descargado en Ollama vale).
- Si al ejecutar el script 4 ves un error de conexion, comprueba que
  `ollama serve` sigue activo en otra terminal.
