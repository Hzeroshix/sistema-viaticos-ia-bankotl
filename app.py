"""
app.py
======
Frontend interactivo con Streamlit para el Sistema Inteligente de Viáticos Bankotl / Kotl.
"""
import threading
import time
import requests
import streamlit as st

st.set_page_config(
    page_title="Viáticos Inteligentes | Bankotl & Kotl",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

URL_API = "http://127.0.0.1:5000"

# --- INICIO ÚNICO DEL BACKEND FLASK EN HILO INTERNO (AHORRA MEMORIA RAM) ---
@st.cache_resource
def arrancar_backend_flask():
    try:
        r = requests.get(f"{URL_API}/health", timeout=1)
        if r.status_code == 200:
            return True
    except Exception:
        pass

    def correr_servidor():
        from api import app as flask_app
        flask_app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)

    hilo = threading.Thread(target=correr_servidor, daemon=True)
    hilo.start()

    for _ in range(60):
        try:
            r = requests.get(f"{URL_API}/health", timeout=1)
            if r.status_code == 200:
                return True
        except Exception:
            time.sleep(1)
    return False

arrancar_backend_flask()

if "historial" not in st.session_state:
    st.session_state.historial = [
        {
            "role": "assistant",
            "content": (
                "👋 **¡Hola! Soy tu Asistente Inteligente de Viáticos para Bankotl y Kotl.**\n\n"
                "Puedo orientarte con:\n"
                "- Consulta de **datos fiscales y RFC** para facturación.\n"
                "- Reglas para **Uber, taxis y gastos de traslado**.\n"
                "- Plazos máximos de comprobación (**5 días hábiles**).\n"
                "- Análisis y validación de tus **facturas o tickets** (adjunta la imagen en la barra lateral).\n\n"
                "*¿En qué puedo orientarte hoy?*"
            )
        }
    ]

if "empresa_seleccionada" not in st.session_state:
    st.session_state.empresa_seleccionada = "Autodetectar por consulta"
if "total_consultas" not in st.session_state:
    st.session_state.total_consultas = 0
if "latencias" not in st.session_state:
    st.session_state.latencias = []

# --- BARRA LATERAL ---
with st.sidebar:
    st.markdown("### 🏛️ **Entorno Corporativo**")
    opcion_empresa = st.selectbox(
        "Filial de operación:", ["Autodetectar por consulta", "Bankotl", "Kotl"], index=0
    )
    if opcion_empresa != st.session_state.empresa_seleccionada:
        st.session_state.empresa_seleccionada = opcion_empresa
    st.markdown("---")
    st.markdown("### 📸 **Comprobante de Gasto**")
    archivo_imagen = st.file_uploader(
        "Cargar imagen del gasto:", type=["png", "jpg", "jpeg"]
    )
    if archivo_imagen is not None:
        st.image(archivo_imagen, caption="Vista previa del comprobante", use_container_width=True)
    st.markdown("---")
    st.markdown("### 📊 **Métricas de la Sesión**")
    st.metric("Consultas procesadas", st.session_state.total_consultas)
    if st.session_state.latencias:
        prom = sum(st.session_state.latencias) / len(st.session_state.latencias)
        st.metric("Latencia promedio", f"{prom:.3f} s")
    if st.button("🗑️ Reiniciar conversación", use_container_width=True):
        st.session_state.historial = [st.session_state.historial[0]]
        st.session_state.total_consultas = 0
        st.session_state.latencias = []
        st.rerun()

# --- ENCABEZADO ---
st.title("💼 Sistema Inteligente de Viáticos")
st.markdown("Asistente Corporativo Multimodal con NLP, Visión Artificial y Reglas de Negocio")

# Estado de la API
try:
    r_h = requests.get(f"{URL_API}/health", timeout=2)
    if r_h.status_code == 200:
        mod = r_h.json().get("modelos_cargados", {})
        nlp_txt = "🟢 NLP activo" if mod.get("nlp") else "🟡 NLP inactivo"
        vis_txt = "🟢 ResNet50 activo" if mod.get("vision_resnet50") else "🟡 ResNet50 inactivo"
        st.caption(f"**Estado del Backend:** 🟢 En línea | {nlp_txt} | {vis_txt}")
except Exception:
    st.caption("🔴 **Backend desconectado:** Inicia la API Flask en el puerto 5000.")

st.markdown("---")

# Renderizar mensajes
for msg in st.session_state.historial:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Entrada de usuario
prompt_usuario = st.chat_input("Escribe tu consulta o pregunta sobre el comprobante adjunto...")
if prompt_usuario:
    st.session_state.historial.append({"role": "user", "content": prompt_usuario})
    with st.chat_message("user"):
        st.markdown(prompt_usuario)

    empresa_ctx = None
    if st.session_state.empresa_seleccionada != "Autodetectar por consulta":
        empresa_ctx = st.session_state.empresa_seleccionada.lower()

    with st.chat_message("assistant"):
        with st.spinner("Procesando consulta..."):
            t0 = time.time()
            try:
                if archivo_imagen is not None:
                    archivo_imagen.seek(0)
                    archivos = {"imagen": (archivo_imagen.name, archivo_imagen.read(), archivo_imagen.type)}
                    data_form = {
                        "mensaje": prompt_usuario,
                        "empresa_clave": empresa_ctx if empresa_ctx else ""
                    }
                    r = requests.post(f"{URL_API}/predict", files=archivos, data=data_form, timeout=30)
                else:
                    payload = {
                        "mensaje": prompt_usuario,
                        "contexto": {"empresa_clave": empresa_ctx} if empresa_ctx else {}
                    }
                    r = requests.post(f"{URL_API}/chat", json=payload, timeout=20)

                lat = time.time() - t0
                st.session_state.latencias.append(lat)
                st.session_state.total_consultas += 1

                if r.status_code == 200:
                    data_r = r.json()
                    resp_txt = data_r.get("respuesta_agente", "Sin respuesta.")
                    st.markdown(resp_txt)

                    meta = data_r.get("entidades", {})
                    vis = data_r.get("analisis_visual")

                    with st.expander("🔍 Detalles técnicos"):
                        st.write(f"• **Intención:** `{data_r.get('intencion_detectada')}`")
                        st.write(f"• **Confianza NLP:** `{data_r.get('confianza_nlp', 0.0) * 100:.1f}%`")
                        if vis:
                            st.write(f"• **Clasificación imagen:** `{vis.get('clase_visual')}` ({vis.get('confianza_visual', 0.0) * 100:.1f}%)")
                        st.write(f"• **Latencia:** `{lat:.3f} s`")

                    st.session_state.historial.append({"role": "assistant", "content": resp_txt})
                else:
                    err = f"⚠️ Error {r.status_code}: {r.text}"
                    st.error(err)
                    st.session_state.historial.append({"role": "assistant", "content": err})
            except Exception as e:
                err = f"🔴 Error de conexión con la API: {e}"
                st.error(err)
                st.session_state.historial.append({"role": "assistant", "content": err})
