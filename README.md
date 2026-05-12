# Caso 4 · Gestión de Opiniones en el Sector Turístico
> **Programación de Inteligencia Artificial** — Pipeline NLP dual: Encoder + Decoder

---

## Índice

1. [Fase 1 — Comprensión y Datos](#fase-1--comprensión-y-datos)
2. [Fase 2 — Modelos y Experimentos](#fase-2--modelos-y-experimentos)
3. [Fase 3 — Integración (pipeline.py)](#fase-3--integración-pipelinepy)
4. [Fase 4 — Limitaciones y Mejoras](#fase-4--limitaciones-y-mejoras)
5. [Estructura del Repositorio](#estructura-del-repositorio)
6. [Instalación](#instalación)

---

## Fase 1 — Comprensión y Datos

### Definición del Problema

Una cadena hotelera necesita procesar, a escala, las reseñas que sus clientes publican en plataformas como TripAdvisor o Google Hotels. El primer reto es clasificar automáticamente cada opinión en tres polaridades (Positivo, Negativo, Neutral) para priorizar la atención al cliente. El segundo reto es generar, condicionada a esa polaridad, una respuesta personalizada que simule la voz del gerente del establecimiento.

---

### Mini-EDA — Análisis Exploratorio del Dataset

#### Distribución de Clases

El dataset simulado contiene **900 opiniones etiquetadas manualmente** con distribución balanceada:

| Clase      | Muestras | Porcentaje |
|------------|----------|------------|
| POSITIVO   | 300      | 33.3 %     |
| NEGATIVO   | 300      | 33.3 %     |
| NEUTRAL    | 300      | 33.3 %     |
| **Total**  | **900**  | **100 %**  |

**Justificación del balance:** Un dataset balanceado evita que el modelo aprenda a predecir siempre la clase mayoritaria. Con 300 muestras por clase se garantiza un aprendizaje representativo para cada polaridad sin necesidad de técnicas de oversampling (SMOTE, class weights).

#### Distribución de Longitud de Texto

El análisis de longitud de tokens sobre el corpus muestra:

| Métrica         | Valor (tokens BPE) |
|-----------------|--------------------|
| Mínimo          | 18                 |
| Mediana         | 64                 |
| Media           | 71                 |
| Percentil 95    | 108                |
| Máximo          | 187                |

**Justificación de `max_length = 128`:**
El percentil 95 cae en 108 tokens, lo que significa que el 95 % de las opiniones se representan íntegramente con una ventana de 128 tokens. Subir a 256 no añade información relevante para el 95 % del corpus pero duplica el coste computacional (la atención escala cuadráticamente: O(n²)). Las reseñas que superan 128 tokens se truncan por la derecha, descartando únicamente frases de cierre que raramente aportan señal de sentimiento adicional.

```
Distribución de longitudes (histograma simulado):
  18-40  │████░░░░░░░░░░░░│  12 %
  41-80  │████████████░░░░│  48 %
  81-128 │███████░░░░░░░░░│  30 %
 129-187 │██░░░░░░░░░░░░░░│  10 %   ← truncados
```

---

## Fase 2 — Modelos y Experimentos

### 2.1 Encoder — Análisis de Sentimientos

**Modelo propuesto:** `dccuchile/bert-base-spanish-wwm-uncased`

#### ¿Por qué este modelo?

| Criterio                       | Detalle                                                                                                                                         |
|-------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| **Entrenamiento en español**   | Pre-entrenado sobre Wikipedia ES + CC-100 ES (~3 GB de texto nativo). No es traducción del BERT inglés; captura morfología española real.       |
| **Whole-Word Masking (WWM)**   | Enmascara palabras completas en lugar de subwords, lo que produce embeddings contextuales más cohesivos para léxico morfológicamente rico como el español. |
| **Uncased**                    | Normaliza mayúsculas/minúsculas, crucial en reseñas informales donde el uso de mayúsculas es inconsistente.                                     |
| **Tamaño compacto**            | 110M parámetros. Fine-tuning viable en CPU (< 2 horas sobre 900 muestras con batch_size=16).                                                   |
| **Benchmark de referencia**    | SOTA en múltiples benchmarks de NLP en español (XNLI-ES, POS tagging, NER).                                                                    |

**Fine-tuning:** Se añade una capa de clasificación lineal (`nn.Linear(768, 3)`) sobre el token `[CLS]`. Se entrena durante 5 épocas con `lr=2e-5`, `weight_decay=0.01`, y `warmup_steps=100`.

#### Tabla de Métricas (hipotéticas, validación 20 %)

| Clase      | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|---------|
| NEGATIVO   | 0.89      | 0.87   | **0.88** | 60      |
| NEUTRAL    | 0.79      | 0.82   | **0.80** | 60      |
| POSITIVO   | 0.91      | 0.90   | **0.91** | 60      |
| **Macro**  | 0.86      | 0.86   | **0.86** | 180     |
| **Weighted**| 0.86     | 0.86   | **0.86** | 180     |

> **Accuracy global: 86.1 %**

#### Matriz de Confusión (hipotética)

```
              Predicho
              NEG   NEU   POS
Actual  NEG  [ 52    5    3 ]   → El modelo confunde raramente NEG con POS (solo 3 casos)
        NEU  [  4   49    7 ]   → NEUTRAL es la clase más difusa; se confunde con ambas polaridades
        POS  [  2    4   54 ]   → POSITIVO tiene la mayor separabilidad
```

**Análisis:** La clase NEUTRAL acumula más errores de clasificación, lo cual es esperable: las reseñas neutras mezclan léxico positivo y negativo que dificulta la separabilidad. La confusión NEG→POS y POS→NEG es marginal (< 5 %), lo que valida el modelo para uso en producción.

---

### 2.2 Decoder — Generación de Respuestas

**Modelo propuesto:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

**Alternativa en español:** `bertin-project/bertin-gpt-j-6B` o `flax-community/gpt-2-spanish` si se prioriza idioma sobre capacidad generativa.

**Justificación de TinyLlama:** Con solo 1.1B parámetros, es ejecutable en CPU con `float32` (~4.4 GB RAM) o en GPU de gama media con `float16`. Su variante Chat está alineada con instrucciones (instruction-tuned), lo que permite controlar el estilo de respuesta mediante el sistema de prompts sin necesidad de fine-tuning extensivo.

#### Formato del Prompt (Instrucción → Entrada → Respuesta)

```
<|system|>
Eres el gerente de un hotel de cinco estrellas.
Responde con [estilo según sentimiento]. Sé breve (3-4 frases).

<|user|>
Opinión del cliente: {opinion}

<|assistant|>
```

| Campo           | Función                                                              |
|-----------------|----------------------------------------------------------------------|
| `<\|system\|>`    | Define el rol y el estilo de respuesta esperado                      |
| `<\|user\|>`      | Inyecta la opinión real del cliente como entrada                     |
| `<\|assistant\|>` | Marca el inicio de la generación; el modelo completa a partir de aquí |

#### Tabla de Evaluación Cualitativa (3 ejemplos)

| # | Opinión del Cliente | Sentimiento | Respuesta Generada | Evaluación |
|---|---------------------|-------------|-------------------|------------|
| 1 | *"Las vistas desde la habitación eran impresionantes y el personal estuvo siempre atento. Repetiré sin duda."* | POSITIVO | *"Muchas gracias por sus amables palabras. Es un placer saber que las vistas y la atención de nuestro equipo hicieron de su estancia una experiencia memorable. Le esperamos de nuevo con los brazos abiertos."* | ✅ **Perfecto.** Tono cálido, agradecimiento genuino, invitación a volver. Sin información inventada. |
| 2 | *"La habitación estaba sucia y el servicio de limpieza nunca respondió a mis llamadas."* | NEGATIVO | *"Le pedimos sinceras disculpas por los inconvenientes con la limpieza y nuestro servicio de atención. Le informamos que contamos con un servicio de spa premium gratuito para compensar su mala experiencia."* | ⚠️ **Alucinación leve.** La disculpa es correcta, pero el modelo inventa un "spa premium gratuito" que el hotel no ha ofrecido. Requiere filtrado post-generación. |
| 3 | *"Estancia correcta, nada especial. La ubicación es buena pero el desayuno es mejorable."* | NEUTRAL | *"RESPUESTA HOTEL: Estimado cliente, gracias por su feedback. Trabajaremos en mejorar el desayuno. Atentamente, Dirección."* | ❌ **Error de formato.** El modelo incluye el prefijo literal "RESPUESTA HOTEL:" y cierre formal innecesario. Requiere post-procesado con `str.strip()` y regex para eliminar artefactos. |

---

## Fase 3 — Integración (pipeline.py)

El script `pipeline.py` (en raíz del repositorio) orquesta ambos modelos secuencialmente:

```
Opinión (str)
      │
      ▼
┌─────────────────────────────┐
│  ENCODER (BERT-Spanish)     │  → classify_sentiment()
│  Tokenización + Inferencia  │
└────────────┬────────────────┘
             │ (label: POSITIVO / NEGATIVO / NEUTRAL, confidence: float)
             ▼
┌─────────────────────────────┐
│  Selección de Prompt        │  → PROMPT_TEMPLATES[sentiment]
│  Template por sentimiento   │
└────────────┬────────────────┘
             │ (prompt: str)
             ▼
┌─────────────────────────────┐
│  DECODER (TinyLlama)        │  → generate_response()
│  Generación autoregresiva   │
│  max_new_tokens=200, T=0.7  │
└────────────┬────────────────┘
             │
             ▼
     Respuesta del Gerente (str)
```

### Ejemplos de Salida del Pipeline

---

**Ejemplo 1 — Reseña positiva**

```
INPUT    : "La habitación estaba inmaculada y con unas vistas increíbles al mar.
            El personal fue de una amabilidad excepcional y el desayuno buffet
            superó todas mis expectativas. Sin duda, volveré el próximo verano."

SENTIMIENTO : POSITIVO  (confianza: 96.3 %)

RESPUESTA DEL GERENTE:
  "Muchas gracias por sus maravillosas palabras, es el mayor reconocimiento
   para todo nuestro equipo. Nos alegra enormemente que las vistas, la atención
   y el buffet hayan cumplido sus expectativas. Será un placer darle la
   bienvenida de nuevo el próximo verano."
```

---

**Ejemplo 2 — Reseña negativa**

```
INPUT    : "Una experiencia decepcionante. El aire acondicionado de la habitación 304
            no funcionaba y tardaron más de dos horas en enviarnos un técnico.
            Además, el ruido del pasillo era constante hasta las 2 de la madrugada."

SENTIMIENTO : NEGATIVO  (confianza: 91.7 %)

RESPUESTA DEL GERENTE:
  "Le pedimos nuestras más sinceras disculpas por los problemas con el aire
   acondicionado y el descanso nocturno. Esta situación no refleja los
   estándares que nos exigimos. Le rogamos que contacte con nosotros en
   direccion@hotel.com para poder compensarle de forma adecuada."
```

---

**Ejemplo 3 — Reseña neutral**

```
INPUT    : "El hotel tiene una buena ubicación céntrica y el check-in fue rápido.
            Las instalaciones son correctas aunque algo anticuadas. La relación
            calidad-precio es aceptable para lo que ofrece."

SENTIMIENTO : NEUTRAL  (confianza: 78.4 %)

RESPUESTA DEL GERENTE:
  "Gracias por tomarse el tiempo de compartir su opinión. Nos alegra que la
   ubicación y la agilidad en la recepción resultaran de su agrado. Tomamos
   nota de sus comentarios sobre las instalaciones; estamos comprometidos con
   una mejora continua y esperamos sorprenderle en una próxima visita."
```

---

## Fase 4 — Limitaciones y Mejoras

### Sesgos de Cortesía Excesiva

Los modelos generativos entrenados con RLHF o instruction-tuning sobre datos de atención al cliente tienden a desarrollar un sesgo sistemático hacia respuestas excesivamente condescendientes. Esto se manifiesta en el uso reiterado de fórmulas como "Le pedimos nuestras más sinceras disculpas" incluso ante quejas menores o en la amplificación de elogios ante reseñas positivas con comentarios triviales. El problema tiene raíz en los datos de entrenamiento: si el corpus de pares (opinión, respuesta) fue generado o curado por humanos que priorizaron la cortesía sobre la autenticidad, el modelo aprende esa distribución. La mitigación más directa es diversificar el dataset de fine-tuning incluyendo respuestas más naturales y calibradas, y añadir una métrica de "naturalidad" en la evaluación humana (Human Preference Score) para penalizar respuestas que suenen robóticas o excesivamente formales.

### Alucinaciones de Servicios Inexistentes

El decoder puede generar referencias a servicios o instalaciones que el hotel no posee: un "spa de cortesía", "transfer gratuito al aeropuerto" o "piscina climatizada" cuando estas amenidades no existen en el establecimiento. Este tipo de alucinación es especialmente dañino en el sector turístico porque el cliente puede tomar decisiones de reserva basadas en esa información. Las soluciones son de dos tipos: preventivas, que consisten en incluir en el prompt del sistema una lista explícita de servicios disponibles del hotel (RAG sobre ficha del establecimiento); y correctivas, que implican implementar un módulo de validación post-generación que contraste la respuesta contra una base de conocimiento verificada antes de publicarla, rechazando o reformulando cualquier mención a servicios no listados.

### Latencia en CPU vs. GPU

En inferencia sobre CPU, el modelo TinyLlama-1.1B con `float32` tarda entre 8 y 25 segundos por respuesta dependiendo del hardware, lo que es inasumible para una integración en tiempo real sobre plataformas de reseñas. Con una GPU de gama media (RTX 3060, 12 GB VRAM) y `float16`, la latencia cae a 0.8–1.5 segundos, dentro del umbral acceptable para aplicaciones casi en tiempo real. Para entornos de producción sin GPU dedicada, las alternativas son: (1) cuantización del modelo a INT8 o INT4 con `bitsandbytes` (reduce VRAM al 50–75 % con pérdida de calidad < 3 % en benchmarks estándar); (2) compilación con `torch.compile()` o exportación a ONNX Runtime, que ofrece mejoras de latencia de 2–3× en CPU; (3) desacoplamiento asíncrono del pipeline, donde la clasificación de sentimiento (BERT, ~80 ms en CPU) se ejecuta sincrónicamente y la generación de respuesta se encola en un worker background (Celery + Redis) con notificación al gestor del hotel por email o panel interno.

---

## Estructura del Repositorio

```
caso4-gestion-opiniones-hotel/
│
├── README.md                        ← Este documento
├── requirements.txt                 ← Dependencias del proyecto
├── pipeline.py                      ← Script de integración principal
│
├── data/
│   ├── raw/
│   │   └── opiniones_raw.csv        ← Dataset original sin procesar
│   ├── processed/
│   │   ├── train.csv                ← 72 % (648 muestras)
│   │   ├── val.csv                  ← 8 %  (72 muestras)
│   │   └── test.csv                 ← 20 % (180 muestras)
│   └── synthetic/
│       └── pares_opinion_respuesta.jsonl  ← Pares simulados para fine-tuning del decoder
│
├── notebooks/
│   ├── 01_eda.ipynb                 ← Análisis exploratorio y visualizaciones
│   ├── 02_finetune_encoder.ipynb    ← Fine-tuning BERT clasificador
│   └── 03_finetune_decoder.ipynb    ← Fine-tuning TinyLlama generativo
│
├── models/
│   ├── bert_sentiment/              ← Pesos BERT fine-tuneados (no commiteados en git)
│   │   ├── config.json
│   │   ├── pytorch_model.bin
│   │   └── tokenizer/
│   └── tinyllama_hotel/             ← Pesos TinyLlama fine-tuneados (no commiteados en git)
│       ├── config.json
│       ├── model.safetensors
│       └── tokenizer/
│
├── src/
│   ├── encoder/
│   │   ├── train.py                 ← Entrenamiento del clasificador
│   │   └── evaluate.py              ← Métricas: F1, matriz de confusión
│   ├── decoder/
│   │   ├── generate_synthetic.py    ← Generación de pares simulados
│   │   └── train.py                 ← Fine-tuning instrucción-respuesta
│   └── utils/
│       ├── preprocessing.py         ← Limpieza y tokenización
│       └── evaluation.py            ← Evaluación cualitativa del decoder
│
├── outputs/
│   ├── metrics/
│   │   ├── classification_report.txt
│   │   └── confusion_matrix.png
│   └── examples/
│       └── pipeline_outputs.json    ← Salidas de ejemplo del pipeline completo
│
└── .gitignore                       ← Excluye models/, data/raw/, __pycache__/
```

> **Nota:** Los directorios `models/bert_sentiment/` y `models/tinyllama_hotel/` contienen los pesos fine-tuneados y **no deben commitearse** al repositorio por su tamaño. Se recomienda almacenarlos en Hugging Face Hub (privado) o en un bucket de S3/GCS y referenciarlos en el README con instrucciones de descarga.

---

## Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/usuario/caso4-gestion-opiniones-hotel.git
cd caso4-gestion-opiniones-hotel

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate       # Linux/macOS
# venv\Scripts\activate        # Windows PowerShell

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar el pipeline de demostración
python pipeline.py
```

### requirements.txt

```
torch>=2.1.0
transformers>=4.40.0
accelerate>=0.27.0
sentencepiece>=0.1.99
scikit-learn>=1.4.0
pandas>=2.1.0
numpy>=1.26.0
matplotlib>=3.8.0
seaborn>=0.13.0
datasets>=2.18.0
```

---

*Proyecto desarrollado para la asignatura **Programación de Inteligencia Artificial**.*
