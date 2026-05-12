"""
pipeline.py — Caso 4: Gestión de Opiniones en el Sector Turístico
=================================================================
Arquitectura dual:
  • Encoder : dccuchile/bert-base-spanish-wwm-uncased  (clasificación de sentimiento)
  • Decoder : TinyLlama/TinyLlama-1.1B-Chat-v1.0       (generación de respuesta)

Uso:
    python pipeline.py

Requisitos:
    pip install transformers torch accelerate sentencepiece
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    pipeline,
)

# ──────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────

# Rutas a los modelos fine-tuneados locales.
# Si aún no se ha hecho fine-tuning, se usan los modelos base como placeholder.
ENCODER_MODEL_PATH = "dccuchile/bert-base-spanish-wwm-uncased"   # → reemplazar por "./models/bert_sentiment"
DECODER_MODEL_PATH = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"       # → reemplazar por "./models/tinyllama_hotel"

ENCODER_LABELS = {0: "NEGATIVO", 1: "NEUTRAL", 2: "POSITIVO"}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LENGTH_ENCODER = 128   # justificado por distribución de longitudes (percentil 95 ≈ 110 tokens)
MAX_NEW_TOKENS     = 200   # suficiente para una respuesta de gerente concisa


# ──────────────────────────────────────────────
# 1. CARGA DE MODELOS
# ──────────────────────────────────────────────

def load_encoder(model_path: str):
    """Carga el tokenizador y modelo BERT para clasificación de sentimiento."""
    print(f"[INFO] Cargando encoder desde: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=3,
        ignore_mismatched_sizes=True,   # necesario si se carga modelo base sin cabeza de clasificación
    )
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def load_decoder(model_path: str):
    """Carga el tokenizador y modelo generativo (TinyLlama) para respuestas."""
    print(f"[INFO] Cargando decoder desde: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    if DEVICE == "cpu":
        model.to(DEVICE)
    model.eval()
    return tokenizer, model


# ──────────────────────────────────────────────
# 2. ENCODER — ANÁLISIS DE SENTIMIENTO
# ──────────────────────────────────────────────

def classify_sentiment(
    opinion: str,
    tokenizer,
    model,
) -> tuple[str, float]:
    """
    Clasifica la opinión como POSITIVO / NEUTRAL / NEGATIVO.

    Returns:
        label      : etiqueta de sentimiento (str)
        confidence : probabilidad máxima del softmax (float)
    """
    inputs = tokenizer(
        opinion,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH_ENCODER,
        padding="max_length",
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs      = torch.softmax(logits, dim=-1).squeeze()
    pred_idx   = torch.argmax(probs).item()
    confidence = probs[pred_idx].item()

    return ENCODER_LABELS[pred_idx], round(confidence, 4)


# ──────────────────────────────────────────────
# 3. DECODER — GENERACIÓN DE RESPUESTA
# ──────────────────────────────────────────────

PROMPT_TEMPLATES = {
    "POSITIVO": (
        "<|system|>\n"
        "Eres el gerente de un hotel de cinco estrellas. "
        "Responde con calidez y agradecimiento sincero. Sé breve (3-4 frases).\n"
        "<|user|>\n"
        "Opinión del cliente: {opinion}\n"
        "<|assistant|>\n"
    ),
    "NEGATIVO": (
        "<|system|>\n"
        "Eres el gerente de un hotel de cinco estrellas. "
        "Responde con disculpa profesional, empatía y ofrece solución concreta. Sé breve (3-4 frases).\n"
        "<|user|>\n"
        "Opinión del cliente: {opinion}\n"
        "<|assistant|>\n"
    ),
    "NEUTRAL": (
        "<|system|>\n"
        "Eres el gerente de un hotel de cinco estrellas. "
        "Agradece el feedback y menciona el compromiso de mejora continua. Sé breve (3-4 frases).\n"
        "<|user|>\n"
        "Opinión del cliente: {opinion}\n"
        "<|assistant|>\n"
    ),
}


def generate_response(
    opinion: str,
    sentiment: str,
    tokenizer,
    model,
) -> str:
    """
    Genera la respuesta del gerente condicionada al sentimiento detectado.

    El formato del prompt sigue el esquema Instrucción → Entrada → Respuesta
    compatible con el chat template de TinyLlama (<|system|>, <|user|>, <|assistant|>).
    """
    prompt   = PROMPT_TEMPLATES[sentiment].format(opinion=opinion)
    inputs   = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_len = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decodificar solo los tokens nuevos (excluir el prompt)
    new_tokens = output_ids[0][input_len:]
    response   = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return response


# ──────────────────────────────────────────────
# 4. PIPELINE COMPLETO
# ──────────────────────────────────────────────

def run_pipeline(opinion: str, enc_tok, enc_model, dec_tok, dec_model) -> dict:
    """
    Procesa una opinión de principio a fin.

    Returns:
        dict con claves: opinion, sentiment, confidence, manager_response
    """
    # Paso 1 — Clasificación de sentimiento
    sentiment, confidence = classify_sentiment(opinion, enc_tok, enc_model)

    # Paso 2 — Generación de respuesta
    response = generate_response(opinion, sentiment, dec_tok, dec_model)

    result = {
        "opinion"          : opinion,
        "sentiment"        : sentiment,
        "confidence"       : confidence,
        "manager_response" : response,
    }
    return result


def print_result(result: dict) -> None:
    sep = "─" * 70
    print(f"\n{sep}")
    print(f"  OPINIÓN    : {result['opinion']}")
    print(f"  SENTIMIENTO: {result['sentiment']}  (confianza: {result['confidence']:.2%})")
    print(f"  RESPUESTA  :\n    {result['manager_response']}")
    print(sep)


# ──────────────────────────────────────────────
# 5. EJEMPLOS DE DEMOSTRACIÓN
# ──────────────────────────────────────────────

DEMO_OPINIONS = [
    # Positiva
    (
        "La habitación estaba inmaculada y con unas vistas increíbles al mar. "
        "El personal fue de una amabilidad excepcional y el desayuno buffet superó todas "
        "mis expectativas. Sin duda, volveré el próximo verano."
    ),
    # Negativa
    (
        "Una experiencia decepcionante. El aire acondicionado de la habitación 304 no "
        "funcionaba y tardaron más de dos horas en enviarnos un técnico. Además, el ruido "
        "del pasillo era constante hasta las 2 de la madrugada."
    ),
    # Neutral
    (
        "El hotel tiene una buena ubicación céntrica y el check-in fue rápido. "
        "Las instalaciones son correctas aunque algo anticuadas. La relación calidad-precio "
        "es aceptable para lo que ofrece."
    ),
]


# ──────────────────────────────────────────────
# 6. MAIN
# ──────────────────────────────────────────────

def main():
    print("=" * 70)
    print("   PIPELINE NLP — GESTIÓN DE OPINIONES HOTELERAS")
    print("   Encoder : BERT-Spanish  |  Decoder : TinyLlama-1.1B-Chat")
    print("=" * 70)

    # Carga de modelos (una sola vez)
    enc_tok, enc_model = load_encoder(ENCODER_MODEL_PATH)
    dec_tok, dec_model = load_decoder(DECODER_MODEL_PATH)

    print("\n[INFO] Modelos cargados. Procesando opiniones de demostración...\n")

    for opinion in DEMO_OPINIONS:
        result = run_pipeline(opinion, enc_tok, enc_model, dec_tok, dec_model)
        print_result(result)

    # Modo interactivo opcional
    print("\n[INFO] Modo interactivo. Escribe una opinión (o 'salir' para terminar):\n")
    while True:
        user_input = input("Opinión > ").strip()
        if user_input.lower() in ("salir", "exit", "quit", ""):
            print("Pipeline finalizado.")
            break
        result = run_pipeline(user_input, enc_tok, enc_model, dec_tok, dec_model)
        print_result(result)


if __name__ == "__main__":
    main()