"""
logica_agente.py
================
Cerebro de Inteligencia Artificial para el Sistema de Viáticos Bankotl / Kotl.

Implementa un Agente Inteligente Híbrido (Neuro-Simbólico) que articula:
1. Módulo NLP: Preprocesamiento de 4 pasos, extracción de entidades y clasificación de intenciones.
2. Módulo Visión: Inferencia con ResNet50 (Transfer Learning) sobre comprobantes (facturas vs. tickets).
3. Capa Simbólica: Catálogo fiscal inmutable, reglas normativas (5 días hábiles, XML+PDF) y fallback.

Este módulo es consumido tanto por la API REST (api.py en Flask) como por la interfaz web (app.py en Streamlit).
"""

import io
import re
import time
import unicodedata
from typing import Dict, Any, Optional, Tuple
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.pipeline import Pipeline

# ==============================================================================
# 1. BASE DE CONOCIMIENTO CORPORATIVA Y FISCAL (INMUTABLE)
# ==============================================================================
DATOS_FISCALES = {
    "bankotl": {
        "empresa": "Bankotl Digital",
        "razon_social_oficial": "BANKOTL DIGITAL S.A. DE C.V. INSTITUCIÓN DE BANCA MÚLTIPLE",
        "rfc_oficial": "BSI061110963",
        "domicilio": "Av. Insurgentes Sur 553, Int. Desp. 601, Col. Escandón, Miguel Hidalgo, C.P. 11800, CDMX",
        "uso_cfdi": "G03 (Gastos en general)"
    },
    "kotl": {
        "empresa": "Kotl Servicios Corporativos",
        "razon_social_oficial": "KOTL SERVICIOS CORPORATIVOS S.A. DE C.V.",
        "rfc_oficial": "KSC240101YYY",
        "domicilio": "Av. Insurgentes Sur 553, Int. Desp. 601, Col. Escandón, Miguel Hidalgo, C.P. 11800, CDMX",
        "uso_cfdi": "G03 (Gastos en general)"
    }
}

NOMBRES_CLASES_VISUALES = ["facturas", "tickets"]

# ==============================================================================
# 2. PATRONES SIMBÓLICOS (FILTROS Y EXTRACTORES)
# ==============================================================================
PATRON_AJENO = re.compile(
    r"\b(mascota|mascotas|perro|gato|clima|llover|lluvia|enferm\w*|clinica|medic\w*|"
    r"maleta|aerolinea|futbol|receta|pelicula|fiesta|vestimenta|vacacion\w*|"
    r"incapacidad|prestamo|alberca|gimnasio|wifi|souvenir\w*|regalo\w*)\b"
)

PATRON_VIATICOS = re.compile(
    r"\b(viatico\w*|factur\w*|rfc|razon social|anticipo\w*|remanente|comprob\w*|"
    r"cfdi|xml|pdf|uber|didi|taxi|pension|convencion|primer viaje|dias habiles|"
    r"cerrar|liquidar|bankotl|kotl)\b"
)

PATRON_TRANSPORTE = re.compile(
    r"\b(uber|didi|taxi|traslado|estacionamiento|pension)\b"
)

SALUDOS_PREFIJO = re.compile(
    r"^(hola|buenos dias|buenas tardes|buenas noches|buen dia|que tal|saludos)[,!\s]+"
)

STOPWORDS_ES = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "mas", "pero",
    "sus", "le", "ya", "o", "este", "si", "porque", "esta", "entre", "cuando",
    "muy", "sin", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien",
    "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra",
    "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes",
    "algunos", "unos", "yo", "otro", "otras", "otra", "el", "tanto", "esa",
    "estos", "mucho", "quienes", "nada", "muchos", "cual", "poco", "ella",
    "estar", "estas", "algunas", "algo", "nosotros", "mis", "tus", "ellas",
    "nosotras", "vosostros", "vosostras"
}

# ==============================================================================
# 3. PREPROCESAMIENTO DE TEXTO (4 PASOS: NLP)
# ==============================================================================
def normalizar_texto_base(texto: str) -> str:
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = re.sub(r"[^\w\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

def stem_espanol(palabra: str) -> str:
    for sufijo in ["amiento", "amientos", "aciones", "acion", "adora", "adores", "ieron", "iendo", "arias", "arios", "ismos", "istas", "ando", "ante", "entes", "encia", "anzas", "ables", "ados", "adas", "aron", "aban", "abas", "amos", "emos", "ido", "ida", "ado", "ada", "ero", "era", "es", "os", "as"]:
        if palabra.endswith(sufijo) and len(palabra) - len(sufijo) >= 3:
            return palabra[:-len(sufijo)]
    return palabra

def preprocesar_texto_4_pasos(texto: str) -> str:
    texto_norm = normalizar_texto_base(texto)
    tokens = texto_norm.split()
    tokens_filtrados = [t for t in tokens if t not in STOPWORDS_ES and len(t) > 1]
    stems = [stem_espanol(t) for t in tokens_filtrados]
    return " ".join(stems)

def detectar_entidades_fiscales(texto: str) -> Dict[str, Any]:
    texto_norm = normalizar_texto_base(texto)
    tiene_bankotl = bool(re.search(r"\bbank(otl|pl)?\b", texto_norm))
    tiene_kotl = bool(re.search(r"\bk(otl|pl)?\b", texto_norm))
    menciona_transporte = bool(PATRON_TRANSPORTE.search(texto_norm))

    if tiene_bankotl and not tiene_kotl:
        modo = "especifica"
        clave = "bankotl"
    elif tiene_kotl and not tiene_bankotl:
        modo = "especifica"
        clave = "kotl"
    else:
        modo = "general"
        clave = None

    return {
        "modo_fiscal": modo,
        "empresa_clave": clave,
        "empresa_nombre": DATOS_FISCALES[clave]["empresa"] if clave else "Bankotl / Kotl",
        "menciona_transporte": menciona_transporte
    }

# ==============================================================================
# 4. COMPONENTE VISUAL: TRANSFORMACIÓN Y CONSTRUCCIÓN DE RESNET50
# ==============================================================================
TARGET_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BILINEAR_FILTER = getattr(Image, "Resampling", Image).BILINEAR

class ResizeConPadding:
    def __init__(self, target_size=224, fill=(255, 255, 255)):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        escala = self.target_size / max(w, h)
        nw = max(1, int(round(w * escala)))
        nh = max(1, int(round(h * escala)))
        img_resized = img.resize((nw, nh), BILINEAR_FILTER)

        lienzo = Image.new("RGB", (self.target_size, self.target_size), self.fill)
        ox = (self.target_size - nw) // 2
        oy = (self.target_size - nh) // 2
        lienzo.paste(img_resized, (ox, oy))
        return lienzo

transformacion_eval_vis = transforms.Compose([
    ResizeConPadding(target_size=TARGET_SIZE, fill=(255, 255, 255)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

def construir_resnet50_comprobantes(num_clases=2, device="cpu") -> nn.Module:
    modelo = models.resnet50(weights=None)
    in_feats = modelo.fc.in_features
    modelo.fc = nn.Sequential(
        nn.Dropout(0.35),
        nn.Linear(in_feats, num_clases)
    )
    modelo.to(device)
    modelo.eval()
    return modelo

# ==============================================================================
# 5. CLASE PRINCIPAL: AGENTE INTELIGENTE HÍBRIDO (ORQUESTADOR)
# ==============================================================================
class AgenteViaticosHibrido:
    def __init__(self, modelo_nlp_pipeline: Optional[Pipeline] = None, modelo_vis: Optional[nn.Module] = None, device: str = "cpu"):
        self.modelo_nlp = modelo_nlp_pipeline
        self.modelo_vis = modelo_vis
        self.device = torch.device(device)
        self.umbral_visual = 0.70
        self.umbral_nb = 0.25

    def set_modelo_nlp(self, pipeline: Pipeline):
        self.modelo_nlp = pipeline

    def set_modelo_vision(self, modelo: nn.Module):
        self.modelo_vis = modelo.to(self.device)
        self.modelo_vis.eval()

    def predecir_intencion_texto(self, mensaje: str) -> Tuple[str, float]:
        texto_norm = normalizar_texto_base(mensaje)
        tiene_viaticos = bool(PATRON_VIATICOS.search(texto_norm))

        if PATRON_AJENO.search(texto_norm) and not tiene_viaticos:
            return "fuera_de_dominio", 0.0

        texto_limpio = re.sub(r"[^\w\s]", " ", texto_norm)
        cuerpo_sin_saludo = SALUDOS_PREFIJO.sub("", texto_limpio).strip()
        consulta_final = cuerpo_sin_saludo if len(cuerpo_sin_saludo.split()) >= 3 else mensaje
        texto_proc = preprocesar_texto_4_pasos(consulta_final)

        if not texto_proc.strip():
            return "fuera_de_dominio", 0.0

        if self.modelo_nlp is None:
            return "consultar_datos_fiscales", 1.0

        intencion = str(self.modelo_nlp.predict([texto_proc])[0])
        clf = self.modelo_nlp.named_steps.get("modelo")

        if hasattr(clf, "predict_proba"):
            probs = self.modelo_nlp.predict_proba([texto_proc])[0]
            confianza = float(probs.max())
            if (not tiene_viaticos) and (confianza < self.umbral_nb):
                return "fuera_de_dominio", confianza
        else:
            confianza = 0.90

        return intencion, round(confianza, 4)

    def clasificar_imagen(self, image_bytes: bytes) -> Dict[str, Any]:
        if self.modelo_vis is None:
            return {
                "clase_visual": "desconocido",
                "confianza_visual": 0.0,
                "error": "Modelo visual no cargado en el agente."
            }
        try:
            img = Image.open(io.BytesIO(image_bytes))
            tensor = transformacion_eval_vis(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.modelo_vis(tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            idx_pred = int(probs.argmax())
            clase_pred = NOMBRES_CLASES_VISUALES[idx_pred]
            confianza = float(probs[idx_pred])
            return {
                "clase_visual": clase_pred,
                "confianza_visual": round(confianza, 4),
                "prob_facturas": round(float(probs[0]), 4),
                "prob_tickets": round(float(probs[1]), 4)
            }
        except Exception as e:
            return {
                "clase_visual": "error_lectura",
                "confianza_visual": 0.0,
                "error": f"No se pudo decodificar la imagen: {str(e)}"
            }

    def procesar_consulta(self, mensaje_texto: Optional[str] = None, image_bytes: Optional[bytes] = None, contexto_sesion: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        t0 = time.time()
        mensaje = mensaje_texto.strip() if mensaje_texto else ""
        contexto = contexto_sesion or {}

        entidades = detectar_entidades_fiscales(mensaje) if mensaje else {
            "modo_fiscal": contexto.get("modo_fiscal", "general"),
            "empresa_clave": contexto.get("empresa_clave", None),
            "empresa_nombre": contexto.get("empresa_nombre", "Bankotl / Kotl"),
            "menciona_transporte": False
        }

        empresa_clave = entidades["empresa_clave"] or contexto.get("empresa_clave")
        if empresa_clave:
            entidades["empresa_clave"] = empresa_clave
            entidades["empresa_nombre"] = DATOS_FISCALES[empresa_clave]["empresa"]
            entidades["modo_fiscal"] = "especifica"

        intencion_txt = "sin_texto"
        conf_txt = 0.0
        if mensaje:
            intencion_txt, conf_txt = self.predecir_intencion_texto(mensaje)

        res_vis = None
        if image_bytes is not None:
            res_vis = self.clasificar_imagen(image_bytes)

        respuesta_texto = self._construir_respuesta(intencion_txt, conf_txt, entidades, res_vis)
        latencia = round(time.time() - t0, 4)

        return {
            "mensaje_usuario": mensaje,
            "intencion_detectada": intencion_txt,
            "confianza_nlp": conf_txt,
            "entidades": entidades,
            "analisis_visual": res_vis,
            "respuesta_agente": respuesta_texto,
            "latencia_segundos": latencia,
            "nuevo_contexto_sesion": {
                "empresa_clave": entidades["empresa_clave"],
                "modo_fiscal": entidades["modo_fiscal"],
                "ultimo_comprobante": res_vis["clase_visual"] if res_vis else contexto.get("ultimo_comprobante")
            }
        }

    def _construir_respuesta(self, intencion: str, conf_nlp: float, entidades: Dict[str, Any], res_vis: Optional[Dict[str, Any]]) -> str:
        if intencion == "fuera_de_dominio" and res_vis is None:
            return (
                "⚠️ No identifiqué tu consulta dentro del reglamento oficial de viáticos.\n"
                "Puedes consultarme sobre:\n"
                " 1. Razón social y RFC oficial (Bankotl Digital o Kotl Servicios Corporativos).\n"
                " 2. Recomendaciones de facturación y categorías (como Uber/Taxi en Otros gastos).\n"
                " 3. Plazos límite de cierre (5 días hábiles tras regresar).\n"
                " 4. Requisitos para solicitar anticipos (7 a 15 días previos).\n"
                " 5. Guía de acompañamiento para primer viaje o eventos masivos."
            )

        if entidades["modo_fiscal"] == "especifica" and entidades["empresa_clave"]:
            datos = DATOS_FISCALES[entidades["empresa_clave"]]
            bloque_fiscal = (
                f"Tus datos de facturación corresponden a **{datos['razon_social_oficial']}** "
                f"(RFC: `{datos['rfc_oficial']}`, Domicilio: {datos['domicilio']}, Uso CFDI: `{datos['uso_cfdi']}`)."
            )
        else:
            b = DATOS_FISCALES["bankotl"]
            k = DATOS_FISCALES["kotl"]
            bloque_fiscal = (
                f"Verifica la filial de tu nómina:\n"
                f" • Si eres de **Bankotl**: `{b['razon_social_oficial']}` (RFC: `{b['rfc_oficial']}`).\n"
                f" • Si eres de **Kotl**: `{k['razon_social_oficial']}` (RFC: `{k['rfc_oficial']}`).\n"
                f" • Uso CFDI para ambos casos: `G03 (Gastos en general)`."
            )

        nota_transporte = (
            "\n• **Categoría contable:** Al tratarse de taxi, Uber, traslado o pensión vehicular, "
            "regístralo en la opción de **Otros gastos** dentro del portal."
            if entidades.get("menciona_transporte") else ""
        )

        partes = []
        if res_vis:
            clase_vis = res_vis.get("clase_visual")
            conf_vis = res_vis.get("confianza_visual", 0.0)
            if conf_vis < self.umbral_visual or clase_vis == "error_lectura":
                partes.append(
                    f"⚠️ **Calidad visual insuficiente** (confianza: {conf_vis:.1%}). "
                    "La fotografía no permite distinguir con total certeza si es un ticket o una factura. "
                    "Por favor sube una imagen más nítida, enfocada e iluminada antes de cargarla al portal."
                )
            elif clase_vis == "tickets":
                partes.append(
                    f"🧾 **Diagnóstico visual: TICKET DE COMPRA** (confianza: {conf_vis:.1%}).\n"
                    "• **Validez fiscal:** Un ticket de compra **NO es deducible ni sustituye a un CFDI**.\n"
                    "• **Acción requerida:** Solicita la factura electrónica antes de que termine el mes o "
                    f"al cierre del día para no perder tu gasto. {bloque_fiscal}{nota_transporte}\n"
                    "• **Plazo:** Recuerda que tienes **5 días hábiles** posteriores a tu regreso para comprobar."
                )
            elif clase_vis == "facturas":
                partes.append(
                    f"📄 **Diagnóstico visual: FACTURA FISCAL** (confianza: {conf_vis:.1%}).\n"
                    "• **Validez fiscal:** La estructura visual corresponde a un comprobante fiscal válido.\n"
                    f"• **Datos a verificar:** {bloque_fiscal}{nota_transporte}\n"
                    "• **Acción requerida:** Sube al portal tanto el archivo **PDF como el XML** y guárdalos en tu folio "
                    "antes de enviarlo a autorización de tu gerente."
                )

        if intencion == "saludo" and not res_vis:
            partes.append(
                "👋 ¡Hola! Soy tu Asistente Inteligente de Viáticos para Bankotl y Kotl. "
                "Puedo orientarte con tus datos fiscales, plazos de comprobación, anticipos o clasificar "
                "la foto de tu comprobante para decirte si es ticket o factura. ¿En qué te ayudo hoy?"
            )
        elif intencion == "consultar_datos_fiscales":
            if not res_vis:
                partes.append(f"🏛️ **Datos Fiscales Oficiales:**\n{bloque_fiscal}")
        elif intencion == "recomendaciones_facturacion" and not res_vis:
            partes.append(
                "💡 **Recomendaciones de Facturación:**\n"
                "• Solicita tus facturas al cierre de cada consumo para evitar tickets no facturados.\n"
                "• Los comprobantes de taxi, Uber, traslado o pensión se ingresan en **Otros gastos**.\n"
                "• Guarda tus comprobantes en espera dentro del folio antes de enviarlos a tu gerente.\n"
                f"• {bloque_fiscal}"
            )
        elif intencion == "consultar_plazo_cierre":
            partes.append(
                "⏱️ **Plazos Oficiales de Cierre:**\n"
                "El plazo máximo e improrrogable para liquidar tu cuenta de viáticos es de **5 días hábiles** "
                "posteriores a la fecha de regreso registrada en tu viaje. Recuerda que no comprobar a tiempo "
                "puede generar bloqueos en el portal o descuentos por nómina."
            )
        elif intencion == "solicitar_anticipo":
            partes.append(
                "💰 **Reglas para Solicitud de Anticipos:**\n"
                "• Las solicitudes deben tramitarse en el portal corporativo entre **7 y 15 días previos** a la salida.\n"
                "• Toda solicitud con más de 15 días de anticipación es cancelada automáticamente por sistema.\n"
                "• Si viajas con menos de 7 días de margen (urgencia), se requiere visto bueno de Gerente y Director."
            )
        elif intencion == "guia_primer_viaje":
            partes.append(
                "✈️ **Guía para Viajeros de Primer Viaje y Eventos Masivos:**\n"
                "1. Tramita tu anticipo en el portal con 7 a 15 días de anticipación.\n"
                "2. Factura todos tus consumos solicitando **XML y PDF** con la razón social de tu nómina.\n"
                "3. No deseches los tickets hasta confirmar que recibiste la factura en tu correo.\n"
                "4. Si tienes saldo sobrante al volver, deposita el remanente en sucursal y carga la ficha.\n"
                "5. Cierra tu folio dentro de los 5 días hábiles posteriores a tu llegada."
            )
        elif intencion == "despedida" and not res_vis:
            partes.append("Hasta luego. Buen viaje y éxito con tu comprobación de gastos. ¡Quedo a la orden!")

        return "\n\n".join(partes)
