# Sistema Inteligente y Multimodal de Viáticos Bankotl & Kotl

**Maestría en Inteligencia Artificial**  
**Materia:** Desarrollo de Aplicaciones con Inteligencia Artificial  
**Autor:** Adrián Hinojosa Terán  
**Matrícula:** 2939300  

---

## 📌 Descripción del Proyecto

Aplicación web inteligente con **arquitectura cliente-servidor desacoplada** y un **Agente Híbrido Neuro-Simbólico** diseñada para la gestión, orientación fiscal y comprobación de gastos de viaje de los colaboradores de **Bankotl Digital** y **Kotl Servicios Corporativos**.

El sistema integra:

1. **Módulo de NLP Supervisado:** Pipeline de 4 pasos de preprocesamiento (normalización Unicode NFD, tokenización, depuración de stopwords y stemming morfológico) combinado con un clasificador **Multinomial Naive Bayes** sobre representaciones BoW (1,2-gramas), alcanzando un **98.11% de exactitud (Accuracy)** en la detección de intenciones normativas.
2. **Módulo de Visión Artificial (Deep Learning):** Red neuronal convolucional profunda **ResNet50** entrenada mediante *Transfer Learning* y ajuste fino (*Fine-Tuning*), especializada en clasificar comprobantes fotográficos en **facturas fiscales** vs. **tickets térmicos no deducibles**, con un umbral de incertidumbre del 70% (τ = 0.70).
3. **Capa Simbólica Determinista:** Base de conocimiento inmutable con las razones sociales oficiales y RFCs corporativos (`BSI061110963` para Bankotl y `KSC240101YYY` para Kotl), uso de CFDI (`G03`), imputación obligatoria de plataformas de transporte (Uber, taxi, pensión) en *Otros gastos* y control del plazo legal de comprobación de **5 días hábiles**.
4. **Despliegue Full-Stack de IA:** Backend RESTful implementado en **Flask** (puerto 5000), frontend reactivo en **Streamlit** (puerto 8501) y exposición pública cifrada vía **Cloudflare Tunnel**.

---

## 📂 Estructura del Repositorio

```text
├── logica_agente.py    # Núcleo neuro-simbólico: pipelines de NLP, ResNet50 y reglas fiscales
├── api.py              # Backend REST API en Flask (/health, /chat, /predict)
├── app.py              # Frontend interactivo en Streamlit con métricas y chat
├── requirements.txt    # Especificación de dependencias del proyecto
└── README.md           # Documentación técnica del sistema