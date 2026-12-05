"""
api.py
======
Backend REST API con Flask para el Sistema Inteligente de Viáticos Bankotl / Kotl.
"""
import os
import time
import logging
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import joblib
from logica_agente import AgenteViaticosHibrido, construir_resnet50_comprobantes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("API_Viaticos")

app = Flask(__name__)
CORS(app)

device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Iniciando API en dispositivo: {device}")

# ==============================================================================
# DESCARGA AUTOMÁTICA Y CARGA DE MODELOS ENTRENADOS
# ==============================================================================
RUTA_MODELO_NLP = "mejor_modelo_nlp.joblib"
RUTA_MODELO_VIS = "modelo_visual_resnet50.pth"
URL_MODELO_VIS = "https://huggingface.co/hzeroshix/resnet50-viaticos-bankotl/resolve/main/modelo_visual_resnet50.pth"

modelo_nlp = None
modelo_vis = None

# 1. Cargar modelo NLP (scikit-learn)
try:
    if os.path.exists(RUTA_MODELO_NLP):
        modelo_nlp = joblib.load(RUTA_MODELO_NLP)
        logger.info("Modelo NLP cargado correctamente.")
    else:
        logger.warning(f"No se encontró el archivo {RUTA_MODELO_NLP} en la raíz.")
except Exception as e:
    logger.error(f"Error al cargar modelo NLP: {e}")

# 2. Descargar (si no existe) y cargar modelo visual ResNet50 (PyTorch)
try:
    if not os.path.exists(RUTA_MODELO_VIS):
        logger.info("Descargando modelo visual ResNet50 desde Hugging Face...")
        headers = {"User-Agent": "Mozilla/5.0"}
        with requests.get(URL_MODELO_VIS, headers=headers, stream=True, timeout=90) as r:
            r.raise_for_status()
            with open(RUTA_MODELO_VIS, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        logger.info("Modelo visual descargado correctamente.")

    modelo_vis = construir_resnet50_comprobantes(num_clases=2, device=device)
    checkpoint = torch.load(RUTA_MODELO_VIS, map_location=torch.device(device))
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        modelo_vis.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        modelo_vis.load_state_dict(checkpoint["state_dict"])
    else:
        modelo_vis.load_state_dict(checkpoint)
    modelo_vis.eval()
    logger.info("Modelo visual ResNet50 cargado correctamente.")
except Exception as e:
    logger.error(f"Error al cargar modelo visual ResNet50: {e}")
    modelo_vis = None

# Inicializar Orquestador Híbrido Neuro-Simbólico
agente = AgenteViaticosHibrido(
    modelo_nlp_pipeline=modelo_nlp,
    modelo_vis=modelo_vis,
    device=device
)

# ==============================================================================
# ENDPOINTS REST
# ==============================================================================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "dispositivo": device,
        "modelos_cargados": {
            "nlp": modelo_nlp is not None,
            "vision_resnet50": modelo_vis is not None
        },
        "timestamp": time.time()
    }), 200


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    mensaje = data.get("mensaje", "").strip()
    if not mensaje:
        return jsonify({"error": "Mensaje vacío"}), 400
    contexto = data.get("contexto", {})

    try:
        resultado = agente.procesar_consulta(
            mensaje_texto=mensaje,
            image_bytes=None,
            contexto_sesion=contexto
        )
        return jsonify(resultado), 200
    except Exception as e:
        logger.error(f"Error en /chat: {e}")
        return jsonify({"error": "Error interno al procesar la consulta."}), 500


@app.route("/predict", methods=["POST"])
def predict():
    if "imagen" not in request.files:
        return jsonify({"error": "Falta el archivo 'imagen'"}), 400
    archivo = request.files["imagen"]

    nombre_archivo = (archivo.filename or "").lower()
    if not nombre_archivo.endswith((".jpg", ".jpeg", ".png")):
        return jsonify({"error": "Formato no permitido. Usa JPG, JPEG o PNG."}), 400

    try:
        image_bytes = archivo.read()
        mensaje = request.form.get("mensaje", "")
        empresa_clave = request.form.get("empresa_clave", None)
        contexto = {"empresa_clave": empresa_clave} if empresa_clave else {}

        resultado = agente.procesar_consulta(
            mensaje_texto=mensaje if mensaje else None,
            image_bytes=image_bytes,
            contexto_sesion=contexto
        )
        return jsonify(resultado), 200
    except Exception as e:
        logger.error(f"Error en /predict: {e}")
        return jsonify({"error": "Error interno al analizar el comprobante."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
