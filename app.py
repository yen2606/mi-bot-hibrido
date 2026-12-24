import streamlit as st
from groq import Groq
from gnews import GNews
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import re

st.set_page_config(page_title="Bot Híbrido IA", page_icon="📈", layout="wide")
st.title("📈 Bot Híbrido de Trading con IA")
st.caption("Análisis cuantitativo intradía + razonamiento macroeconómico en tiempo real")

with st.sidebar:
    st.header("⚙️ Configuración")
    clave_guardada = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    clave_usuario = st.text_input("Tu clave de Groq (gsk_...):", value=clave_guardada, type="password")
    
    activo = st.selectbox(
        "Selecciona el activo:",
        ["GC=F (Oro)", "BTC-USD (Bitcoin)", "^GSPC (S&P 500)", "EURUSD=X (Euro/Dólar)"]
    )
    temporalidad = st.selectbox(
        "Temporalidad del gráfico:",
        ["5m (Intradía 5 min)", "15m (Intradía 15 min)", "1h (1 Hora)", "1d (Diario 6 Meses)"]
    )
    simbolo = activo.split(" ")[0]
    nombre_busqueda = activo.split("(")[1].replace(")", "")
    intervalo = temporalidad.split(" ")[0]
    ejecutar = st.button("🚀 Analizar Mercado Ahora", use_container_width=True)

if ejecutar:
    if not clave_usuario.strip():
        st.warning("⚠️ Pega tu clave de Groq (empieza por gsk_...) en la barra izquierda antes de analizar.")
        st.stop()

    cliente_ia = Groq(api_key=clave_usuario.strip())

    with st.spinner(f"Analizando velas de {intervalo} y noticias recientes de {nombre_busqueda}..."):
        # 1. MÓDULO DE NOTICIAS (Solo últimas 24 horas)
        gn = GNews(language='en', country='US', period='1d', max_results=5)
        noticias = gn.get_news(f"{nombre_busqueda} price market")

        titulares_texto = ""
        lista_titulares = []
        for i, item in enumerate(noticias, 1):
            titulo = item.get('title', '')
            if titulo:
                titulares_texto += f"{i}. {titulo}\n"
                lista_titulares.append(titulo)

        # 2. MÓDULO IA
        prompt = f"""
        Actúa como un analista cuantitativo experto en {nombre_busqueda} ({simbolo}).
        Analiza el impacto económico real de estos titulares de hoy:
        {titulares_texto}

        Responde ÚNICAMENTE con dos líneas exactas:
        PUNTAJE: [un número decimal entre -1.00 (muy bajista) y +1.00 (muy alcista)]
        RAZON: [una frase corta en español explicando el porqué]
        """
        modelos_candidatos = [
            m.id for m in cliente_ia.models.list().data
            if any(p in m.id.lower() for p in ["llama", "qwen", "gemma", "deepseek", "mixtral", "gpt"])
            and "guard" not in m.id.lower() and "whisper" not in m.id.lower()
        ]

        respuesta_ia = None
        modelo_usado = ""
        for mod in modelos_candidatos:
            try:
                chat = cliente_ia.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=mod,
                )
                respuesta_ia = chat.choices[0].message.content
                modelo_usado = mod
                break
            except Exception:
                continue

        if not respuesta_ia:
            st.error("⚠️ Ningún modelo respondió en Groq. Intenta de nuevo en unos segundos.")
            st.stop()

        coincidencia = re.search(r"PUNTAJE:\s*([-+]?\d*\.\d+|\d+)", respuesta_ia)
        sentimiento = float(coincidencia.group(1)) if coincidencia else 0.0

        razon_match = re.search(r"RAZON:\s*(.*)", respuesta_ia)
        razon = razon_match.group(1) if razon_match else respuesta_ia

        # 3. MÓDULO MATEMÁTICO ADAPTADO A LA TEMPORALIDAD
        periodo = "2d" if intervalo in ["5m", "15m"] else ("1mo" if intervalo == "1h" else "6mo")
        df = yf.download(simbolo, period=periodo, interval=intervalo, progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Medias rápidas (9 y 21 velas) para reacción ágil
        df['Media_Rapida'] = df['Close'].rolling(9).mean()
        df['Media_Lenta'] = df['Close'].rolling(21).mean()

        precio = float(df['Close'].iloc[-1])
        alcista = float(df['Media_Rapida'].iloc[-1]) > float(df['Media_Lenta'].iloc[-1])

        # Recortar las últimas 80 velas para que el gráfico se vea limpio como en el bróker
        df_grafico = df.tail(80)

    # MOSTRAR RESULTADOS EN PANTALLA
    col1, col2, col3 = st.columns(3)
    col1.metric("Precio Actual (Futuros)", f"${precio:,.2f} USD")
    col2.metric(f"Tendencia ({intervalo})", "ALCISTA 📈" if alcista else "BAJISTA 📉")
    col3.metric("Sentimiento IA (Hoy)", f"{sentimiento:+.2f}")

    st.info(f"**Análisis de la IA ({modelo_usado}):** {razon}")

    # GUARDIÁN DE RIESGO ADAPTADO A INTRADÍA (0.25%) VS DIARIO (1.5%)
    riesgo = 0.0025 if intervalo in ["5m", "15m", "1h"] else 0.015

    if alcista and sentimiento > 0.15:
        st.success(f"✅ **DECISIÓN: SEÑAL DE COMPRA** | Stop-Loss Guardián ({riesgo*100:.2f}%): **${precio * (1 - riesgo):,.2f} USD**")
    elif not alcista and sentimiento < -0.15:
        st.error(f"🔻 **DECISIÓN: SEÑAL DE VENTA** | Stop-Loss Guardián ({riesgo*100:.2f}%): **${precio * (1 + riesgo):,.2f} USD**")
    else:
        st.warning("⏳ **DECISIÓN: ESPERAR** (Los módulos matemático y de noticias no coinciden)")

    # GRÁFICO DE VELAS JAPONESAS INTERACTIVO (Igual que en Exness)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df_grafico.index,
        open=df_grafico['Open'], high=df_grafico['High'],
        low=df_grafico['Low'], close=df_grafico['Close'],
        name="Velas"
    ))
    fig.add_trace(go.Scatter(x=df_grafico.index, y=df_grafico['Media_Rapida'], name="EMA 9", line=dict(color='#2ca02c', width=1.5)))
    fig.add_trace(go.Scatter(x=df_grafico.index, y=df_grafico['Media_Lenta'], name="EMA 21", line=dict(color='#ff7f0e', width=1.5)))
    fig.update_layout(
        title=f"Gráfico Intradía ({intervalo}) - {activo}",
        xaxis_title="Hora / Fecha",
        yaxis_title="Precio (USD)",
        xaxis_rangeslider_visible=False
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📰 Ver titulares de hoy analizados por la IA"):
        for t in lista_titulares:
            st.write(f"- {t}")
