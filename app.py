import streamlit as st
from groq import Groq
from gnews import GNews
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import re

st.set_page_config(page_title="Bot Híbrido IA", page_icon="📈", layout="wide")
st.title("📈 Bot Híbrido de Trading con IA")
st.caption("Sistema de análisis cuantitativo + razonamiento macroeconómico en tiempo real")

with st.sidebar:
    st.header("⚙️ Configuración")
    clave_guardada = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    clave_usuario = st.text_input("Tu clave de Groq (gsk_...):", value=clave_guardada, type="password")
    
    activo = st.selectbox(
        "Selecciona el activo:",
        ["GC=F (Oro)", "BTC-USD (Bitcoin)", "^GSPC (S&P 500)", "EURUSD=X (Euro/Dólar)"]
    )
    simbolo = activo.split(" ")[0]
    nombre_busqueda = activo.split("(")[1].replace(")", "")
    ejecutar = st.button("🚀 Analizar Mercado Ahora", use_container_width=True)

if ejecutar:
    if not clave_usuario.strip():
        st.warning("⚠️ Pega tu clave de Groq (empieza por gsk_...) en la barra izquierda antes de analizar.")
        st.stop()

    cliente_ia = Groq(api_key=clave_usuario.strip())

    with st.spinner(f"Descargando precios y leyendo noticias de {nombre_busqueda}..."):
        # 1. MÓDULO DE NOTICIAS
        gn = GNews(language='en', country='US', period='1d', max_results=5)
        noticias = gn.get_news(f"{nombre_busqueda} price market")

        titulares_texto = ""
        lista_titulares = []
        for i, item in enumerate(noticias, 1):
            titulo = item.get('title', '')
            if titulo:
                titulares_texto += f"{i}. {titulo}\n"
                lista_titulares.append(titulo)

        # 2. DETECTAR AUTOMÁTICAMENTE EL MEJOR MODELO ACTIVO EN GROQ
        modelos_disponibles = [
            m.id for m in cliente_ia.models.list().data
            if "whisper" not in m.id.lower() and "guard" not in m.id.lower()
        ]
        modelo_elegido = modelos_disponibles[0] if modelos_disponibles else "llama-3.1-8b-instant"

        prompt = f"""
        Actúa como un analista cuantitativo experto en {nombre_busqueda} ({simbolo}).
        Analiza el impacto económico real de estos titulares recientes:
        {titulares_texto}

        Responde ÚNICAMENTE con dos líneas exactas:
        PUNTAJE: [un número decimal entre -1.00 (muy bajista) y +1.00 (muy alcista)]
        RAZON: [una frase corta en español explicando el porqué]
        """
        chat = cliente_ia.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=modelo_elegido,
        )
        respuesta_ia = chat.choices[0].message.content

        coincidencia = re.search(r"PUNTAJE:\s*([-+]?\d*\.\d+|\d+)", respuesta_ia)
        sentimiento = float(coincidencia.group(1)) if coincidencia else 0.0

        razon_match = re.search(r"RAZON:\s*(.*)", respuesta_ia)
        razon = razon_match.group(1) if razon_match else respuesta_ia

        # 3. MÓDULO MATEMÁTICO
        df = yf.download(simbolo, period="6mo", interval="1d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df['Media_5'] = df['Close'].rolling(5).mean()
        df['Media_30'] = df['Close'].rolling(30).mean()

        precio = float(df['Close'].iloc[-1])
        alcista = float(df['Media_5'].iloc[-1]) > float(df['Media_30'].iloc[-1])

    # MOSTRAR RESULTADOS EN PANTALLA
    col1, col2, col3 = st.columns(3)
    col1.metric("Precio Actual", f"${precio:,.2f} USD")
    col2.metric("Tendencia Matemática", "ALCISTA 📈" if alcista else "BAJISTA 📉")
    col3.metric("Sentimiento IA", f"{sentimiento:+.2f}")

    st.info(f"**Análisis de la IA ({modelo_elegido}):** {razon}")

    # GUARDIÁN DE RIESGO Y DECISIÓN
    if alcista and sentimiento > 0.15:
        st.success(f"✅ **DECISIÓN: SEÑAL DE COMPRA** | Stop-Loss Guardián sugerido: **${precio * 0.985:,.2f} USD**")
    elif not alcista and sentimiento < -0.15:
        st.error(f"🔻 **DECISIÓN: SEÑAL DE VENTA** | Stop-Loss Guardián sugerido: **${precio * 1.015:,.2f} USD**")
    else:
        st.warning("⏳ **DECISIÓN: ESPERAR** (Los módulos matemático y de noticias no coinciden)")

    # GRÁFICO INTERACTIVO
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name="Precio", line=dict(color='#1f77b4', width=2)))
    fig.add_trace(go.Scatter(x=df.index, y=df['Media_5'], name="Media Rápida (5d)", line=dict(color='#2ca02c', dash='dash')))
    fig.add_trace(go.Scatter(x=df.index, y=df['Media_30'], name="Media Lenta (30d)", line=dict(color='#ff7f0e', dash='dash')))
    fig.update_layout(title=f"Comportamiento Histórico (6 Meses) - {activo}", xaxis_title="Fecha", yaxis_title="Precio (USD)")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📰 Ver titulares analizados por la IA"):
        for t in lista_titulares:
            st.write(f"- {t}")
