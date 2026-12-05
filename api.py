"""
api.py
======
Backend REST API con Flask para el Sistema Inteligente de Viáticos Bankotl / Kotl.
"""
import os
import time
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import joblib
from logica_agente import AgenteViaticosHibrido, construir_resnet50_comprobantes

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("API_Viaticos")

app = Flask(__name__)
CORS(app)

device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Iniciando API en dispositivo: {device}")

modelo_nlp = None
modelo_vis = None

import urllib.request

RUTA_MODELO_VIS = "modelo_visual_resnet50.pth"
URL_MODELO_VIS = "https://huggingface.co/hzeroshix/resnet50-viaticos-bankotl/resolve/main/modelo_visual_resnet50.pth"

if not os.path.exists(RUTA_MODELO_VIS):
    logger.info("Descargando modelo visual ResNet50 desde Hugging Face...")
    urllib.request.urlretrieve(URL_MODELO_VIS, RUTA_MODELO_VIS)
    logger.info("Modelo visual descargado correctamente.")

# Cargar modelo NLP
rutas_nlp = ["/content/mejor_modelo_nlp.joblib", "mejor_modelo_nlp.joblib"]
for r in rutas_nlp:
    if os.path.exists(r):
        try:
            modelo_nlp = joblib.load(r)
            logger.info(f"NLP cargado desde: {r}")
            break
        except Exception as e:
            logger.error(f"Error cargando NLP: {e}")

# Cargar modelo ResNet50
rutas_vis = ["/content/modelo_visual_resnet50.pth", "modelo_visual_resnet50.pth"]
for r in rutas_vis:
    if os.path.exists(r):
        try:
            modelo_vis = construir_resnet50_comprobantes(num_clases=2, device=device)
            modelo_vis.load_state_dict(torch.load(r, map_location=device))
            modelo_vis.eval()
            logger.info(f"ResNet50 cargado desde: {r}")
            break
        except Exception as e:
            logger.error(f"Error cargando ResNet50: {e}")

agente = AgenteViaticosHibrido(modelo_nlp_pipeline=modelo_nlp, modelo_vis=modelo_vis, device=device)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "API Viáticos Inteligentes Bankotl / Kotl",
        "device": str(device),
        "modelos_cargados": {
            "nlp": agente.modelo_nlp is not None,
            "vision_resnet50": agente.modelo_vis is not None
        },
        "timestamp": time.time()
    }), 200

@app.route("/chat", methods=["POST"])
def chat():
    if not request.is_json:
        return jsonify({"error": "Se requiere JSON válido"}), 400
    data = request.get_json()
    mensaje = data.get("mensaje", "").strip()
    if not mensaje:
        return jsonify({"error": "Mensaje vacío"}), 400
    contexto = data.get("contexto", {})
    try:
        resultado = agente.procesar_consulta(mensaje_texto=mensaje, image_bytes=None, contexto_sesion=contexto)
        return jsonify(resultado), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict", methods=["POST"])
def predict():
    if "imagen" not in request.files:
        return jsonify({"error": "Falta el archivo 'imagen'"}), 400
    archivo = request.files["imagen"]
    try:
        image_bytes = archivo.read()
        mensaje = request.form.get("mensaje", "")
        empresa_clave = request.form.get("empresa_clave", None)
        contexto = {"empresa_clave": empresa_clave} if empresa_clave else {}
        resultado = agente.procesar_consulta(mensaje_texto=mensaje if mensaje else None, image_bytes=image_bytes, contexto_sesion=contexto)
        return jsonify(resultado), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
