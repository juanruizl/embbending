"""
Corpus de conocimiento para el sistema RAG.

Contiene aproximadamente 33 fragmentos repartidos en 4 categorias tematicas
en orden estricto (necesario para el coloreado por rangos de indice en
3_visualizar.py):

    - Indices  0-7  : Estructuras de Datos (8 fragmentos)
    - Indices  8-15 : Algoritmos          (8 fragmentos)
    - Indices 16-23 : Python              (8 fragmentos)
    - Indices 24-32 : IA y RAG            (9 fragmentos)

Cada fragmento es una frase autocontenida de 2-4 lineas, incluyendo la
complejidad temporal cuando aplica, para que el LLM pueda generar respuestas
fundamentadas a partir del contexto recuperado.
"""

CORPUS = [
    # ---------------- Estructuras de Datos (indices 0-7) ----------------
    "Una lista enlazada es una estructura de datos lineal en la que cada nodo "
    "almacena un valor y un puntero al siguiente nodo. Permite inserciones y "
    "eliminaciones en tiempo O(1) si se dispone del nodo, pero el acceso a "
    "una posicion arbitraria es O(n) porque hay que recorrerla secuencialmente.",

    "Una pila es una estructura de datos LIFO (Last In, First Out) en la que "
    "el ultimo elemento insertado es el primero en salir. Sus operaciones "
    "push y pop son O(1) y se utiliza tipicamente para gestionar llamadas a "
    "funciones, recorridos DFS y evaluacion de expresiones.",

    "Una cola es una estructura de datos FIFO (First In, First Out) en la que "
    "el primer elemento insertado es el primero en salir. Las operaciones "
    "enqueue y dequeue son O(1) y se usan en planificacion de procesos, "
    "buffers y recorridos BFS sobre grafos.",

    "Un arbol binario de busqueda (BST) es un arbol en el que cada nodo "
    "cumple que su subarbol izquierdo contiene valores menores y el derecho "
    "valores mayores. La busqueda, insercion y eliminacion son O(log n) en "
    "promedio, pero degeneran a O(n) si el arbol queda desbalanceado.",

    "Un arbol AVL es un arbol binario de busqueda autobalanceado en el que la "
    "diferencia de altura entre subarboles de cualquier nodo es como maximo "
    "uno. Mantiene la propiedad de balance mediante rotaciones tras cada "
    "insercion o eliminacion, garantizando O(log n) en el peor caso.",

    "Un heap es un arbol binario casi completo que cumple la propiedad de "
    "heap: en un max-heap cada padre es mayor o igual que sus hijos, y en un "
    "min-heap menor o igual. Permite extraer el maximo o minimo en O(log n) "
    "y es la base de las colas de prioridad y del algoritmo Heapsort.",

    "Una tabla hash almacena pares clave-valor utilizando una funcion hash "
    "que mapea las claves a posiciones de un array. Ofrece insercion, "
    "busqueda y borrado en O(1) en promedio, pero se degrada a O(n) cuando "
    "hay muchas colisiones y la funcion hash es de mala calidad.",

    "Un grafo es un conjunto de nodos (vertices) conectados por aristas, que "
    "pueden ser dirigidas o no dirigidas y ponderadas o no ponderadas. Se "
    "representa habitualmente con listas o matrices de adyacencia y modela "
    "redes sociales, rutas, dependencias y muchas otras relaciones.",

    # ---------------- Algoritmos (indices 8-15) ----------------
    "El algoritmo de Dijkstra calcula el camino mas corto desde un vertice "
    "origen al resto en un grafo con pesos no negativos. Utiliza una cola de "
    "prioridad y tiene complejidad O((V + E) log V) cuando se implementa con "
    "un heap binario.",

    "BFS (Busqueda en Anchura) recorre un grafo por niveles utilizando una "
    "cola FIFO, visitando primero todos los vecinos antes de profundizar. "
    "Tiene complejidad O(V + E) y se utiliza para encontrar el camino mas "
    "corto en grafos no ponderados.",

    "DFS (Busqueda en Profundidad) recorre un grafo avanzando lo mas posible "
    "por cada rama antes de retroceder, usando una pila explicita o "
    "recursion. Su complejidad es O(V + E) y se aplica en deteccion de "
    "ciclos, ordenacion topologica y componentes conexas.",

    "Quicksort es un algoritmo de ordenacion basado en divide y venceras que "
    "elige un pivote y particiona el array en elementos menores y mayores. "
    "Tiene complejidad O(n log n) en el caso promedio y O(n^2) en el peor "
    "caso, aunque suele ser muy rapido en la practica.",

    "Mergesort es un algoritmo de ordenacion estable basado en divide y "
    "venceras que divide el array, ordena las mitades recursivamente y las "
    "mezcla. Tiene complejidad O(n log n) tanto en el caso medio como en el "
    "peor, pero requiere O(n) de memoria adicional.",

    "La programacion dinamica resuelve problemas dividiendolos en "
    "subproblemas solapados cuyas soluciones se memorizan para evitar "
    "recalculos. Convierte recursiones exponenciales en algoritmos "
    "polinomicos, como ocurre con Fibonacci, la mochila o el camino minimo.",

    "La busqueda binaria localiza un elemento en un array ordenado dividiendo "
    "el intervalo de busqueda por la mitad en cada paso. Tiene complejidad "
    "O(log n) y solo es aplicable cuando los datos estan previamente "
    "ordenados.",

    "Un algoritmo voraz (greedy) construye la solucion paso a paso eligiendo "
    "en cada momento la opcion localmente optima con la esperanza de llegar "
    "al optimo global. Funciona en problemas como Huffman, Kruskal o cambio "
    "de monedas con sistemas canonicos, pero no garantiza optimalidad en "
    "general.",

    # ---------------- Python (indices 16-23) ----------------
    "Python es un lenguaje de programacion interpretado, de tipado dinamico "
    "y multiparadigma muy utilizado en ciencia de datos, inteligencia "
    "artificial y desarrollo web. Destaca por su sintaxis legible, su amplia "
    "biblioteca estandar y su gran ecosistema de paquetes en PyPI.",

    "Las listas en Python son secuencias mutables y ordenadas que pueden "
    "contener elementos de cualquier tipo. El acceso por indice es O(1), "
    "pero las inserciones o borrados en el medio son O(n) porque hay que "
    "desplazar elementos.",

    "Los diccionarios en Python son tablas hash que almacenan pares "
    "clave-valor con acceso, insercion y borrado en O(1) en promedio. Desde "
    "Python 3.7 mantienen el orden de insercion y son la estructura clave "
    "para muchos algoritmos de conteo y agrupacion.",

    "Las tuplas en Python son secuencias inmutables y ordenadas, lo que las "
    "hace utiles como claves de diccionario o para agrupar valores que no "
    "deben modificarse. Consumen menos memoria que una lista equivalente y "
    "se pueden desempaquetar facilmente.",

    "Las list comprehensions en Python permiten construir listas de forma "
    "concisa a partir de un iterable con la sintaxis [expr for x in iter if "
    "cond]. Suelen ser mas rapidas y legibles que un bucle for tradicional "
    "que va anadiendo elementos con append.",

    "Los generadores en Python son funciones que producen valores bajo "
    "demanda mediante la palabra clave yield, sin construir toda la "
    "secuencia en memoria. Son ideales para procesar flujos de datos "
    "grandes con consumo de memoria constante.",

    "NumPy es una biblioteca de Python para computacion numerica que "
    "proporciona el array multidimensional ndarray y operaciones vectorizadas "
    "implementadas en C. Es muchisimo mas rapida que las listas nativas para "
    "calculo numerico y es la base de practicamente todo el stack cientifico.",

    "Pandas es una biblioteca de Python para analisis de datos tabulares "
    "construida sobre NumPy. Sus estructuras principales son la Series "
    "(unidimensional) y el DataFrame (bidimensional), y ofrece operaciones "
    "tipo SQL como merge, groupby y filtros vectorizados.",

    # ---------------- IA y RAG (indices 24-32) ----------------
    "Un modelo de lenguaje grande (LLM) es una red neuronal de tipo "
    "transformer entrenada sobre enormes cantidades de texto para predecir "
    "la siguiente palabra. Genera respuestas en lenguaje natural pero su "
    "conocimiento queda congelado en la fecha del entrenamiento.",

    "RAG (Retrieval-Augmented Generation) es una arquitectura que combina "
    "recuperacion de informacion con generacion de texto: primero busca "
    "fragmentos relevantes en un corpus mediante similitud semantica y luego "
    "los pasa como contexto al LLM. Permite respuestas actualizadas, "
    "fundamentadas y verificables sin reentrenar el modelo.",

    "Un embedding es un vector denso de numeros reales que representa el "
    "significado semantico de un texto en un espacio de alta dimension. "
    "Textos con significado parecido producen vectores cercanos, lo que "
    "permite buscar por similitud en lugar de por coincidencia exacta de "
    "palabras.",

    "Una base de datos vectorial almacena embeddings y permite recuperar los "
    "mas similares a un vector de consulta usando indices aproximados como "
    "HNSW o IVF. Ejemplos conocidos son FAISS, Chroma, Pinecone, Milvus y "
    "Weaviate, todos optimizados para busquedas en millones de vectores.",

    "La similitud coseno mide el angulo entre dos vectores como el producto "
    "escalar dividido por el producto de sus normas, dando un valor entre -1 "
    "y 1. Es la metrica mas habitual en RAG porque ignora la magnitud y se "
    "centra en la direccion semantica de los embeddings.",

    "El modelo all-MiniLM-L6-v2 de Sentence Transformers genera embeddings "
    "de 384 dimensiones a partir de texto en multiples idiomas. Es pequeno "
    "(unos 80 MB), rapido y ofrece un compromiso muy bueno entre calidad y "
    "coste, lo que lo hace popular en sistemas RAG.",

    "El chunking es el proceso de dividir documentos largos en fragmentos "
    "manejables antes de generar sus embeddings. Un buen chunking respeta "
    "limites semanticos (parrafos, secciones) y suele incluir cierto "
    "solapamiento para no perder contexto en las fronteras.",

    "Una alucinacion ocurre cuando un LLM genera informacion incorrecta o "
    "inventada presentandola con seguridad. RAG reduce las alucinaciones al "
    "forzar al modelo a basar su respuesta en fragmentos reales recuperados "
    "del corpus en lugar de en su memoria parametrica.",

    "El fine-tuning consiste en reentrenar un modelo preentrenado con datos "
    "especificos de un dominio para adaptarlo a una tarea concreta. Frente "
    "a RAG es mas costoso y menos flexible: cambia los pesos del modelo, "
    "mientras que RAG solo cambia el contexto inyectado en tiempo de "
    "inferencia.",

    "t-SNE (t-distributed Stochastic Neighbor Embedding) es una tecnica de "
    "reduccion de dimensionalidad no lineal que proyecta vectores de alta "
    "dimension a 2 o 3 dimensiones preservando la estructura local. Es muy "
    "util para visualizar como se agrupan los embeddings por similitud "
    "semantica.",
]
