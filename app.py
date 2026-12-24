import streamlit as st
from groq import Groq
from gnews import GNews
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re

st.set_page_config(page_title="Bot Híbrido IA", page_icon="📈", layout="wide")
st.title("📈 Bot Híbrido de Trading con IA + RSI")
st.caption("Sistema cuantitativo estricto: Tendencia + Sentimiento IA (±0.30) + Filtro RSI")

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

    with st.spinner(f"Analizando velas de {intervalo}, RSI y noticias de {nombre_busqueda}..."):
        # 1. MÓDULO DE NOTICIAS (Últimas 24 horas)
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

        # 3. MÓDULO MATEMÁTICO (MEDIAS + RSI 14)
        periodo = "2d" if intervalo in ["5m", "15m"] else ("1mo" if intervalo == "1h" else "6mo")
        df = yf.download(simbolo, period=periodo, interval=intervalo, progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df['Media_Rapida'] = df['Close'].rolling(9).mean()
        df['Media_Lenta'] = df['Close'].rolling(21).mean()

        # Cálculo del RSI (14 periodos)
        delta = df['Close'].diff()
        ganancia = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        perdida = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = ganancia / perdida
        df['RSI'] = 100 - (100 / (1 + rs))

        precio = float(df['Close'].iloc[-1])
        rsi_actual = float(df['RSI'].iloc[-1])
        alcista = float(df['Media_Rapida'].iloc[-1]) > float(df['Media_Lenta'].iloc[-1])

        df_grafico = df.tail(80)

    # MOSTRAR RESULTADOS EN PANTALLA (4 TARJETAS)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precio Actual", f"${precio:,.2f} USD")
    col2.metric(f"Tendencia ({intervalo})", "ALCISTA 📈" if alcista else "BAJISTA 📉")
    col3.metric("Sentimiento IA", f"{sentimiento:+.2f}")
    col4.metric("RSI (14)", f"{rsi_actual:.1f}")

    st.info(f"**Análisis de la IA ({modelo_usado}):** {razon}")

    # GUARDIÁN DE RIESGO ESTRICTO (±0.30 + FILTRO RSI)
    riesgo = 0.0025 if intervalo in ["5m", "15m", "1h"] else 0.015

    if alcista and sentimiento >= 0.30:
        if rsi_actual >= 70:
            st.warning(f"⚠️ **ESPERAR (Sobrecompra):** Tendencia y noticias alcistas, pero el RSI ({rsi_actual:.1f}) está muy alto. Espera un retroceso.")
        else:
            st.success(f"✅ **DECISIÓN: SEÑAL DE COMPRA CONFIRMADA** | Stop-Loss Guardián ({riesgo*100:.2f}%): **${precio * (1 - riesgo):,.2f} USD**")
    elif not alcista and sentimiento <= -0.30:
        if rsi_actual <= 30:
            st.warning(f"⚠️ **ESPERAR (Sobreventa):** Tendencia y noticias bajistas, pero el RSI ({rsi_actual:.1f}) está muy bajo. Riesgo de rebote.")
        else:
            st.error(f"🔻 **DECISIÓN: SEÑAL DE VENTA CONFIRMADA** | Stop-Loss Guardián ({riesgo*100:.2f}%): **${precio * (1 + riesgo):,.2f} USD**")
    else:
        st.warning("⏳ **DECISIÓN: ESPERAR** (Se requiere sentimiento fuerte ≥ +0.30 o ≤ -0.30 alineado con la tendencia)")

    # GRÁFICO INTERACTIVO DOBLE (VELAS + RSI)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.7, 0.3])

    fig.add_trace(go.Candlestick(
        x=df_grafico.index,
        open=df_grafico['Open'], high=df_grafico['High'],
        low=df_grafico['Low'], close=df_grafico['Close'],
        name="Velas"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_grafico.index, y=df_grafico['Media_Rapida'], name="EMA 9", line=dict(color='#2ca02c', width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_grafico.index, y=df_grafico['Media_Lenta'], name="EMA 21", line=dict(color='#ff7f0e', width=1.5)), row=1, col=1)

    # Panel inferior: RSI
    fig.add_trace(go.Scatter(x=df_grafico.index, y=df_grafico['RSI'], name="RSI (14)", line=dict(color='#9467bd', width=2)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    fig.update_layout(
        title=f"Gráfico Intradía ({intervalo}) + RSI - {activo}",
        yaxis_title="Precio (USD)",
        yaxis2_title="RSI",
        xaxis_rangeslider_visible=False,
        height=650
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📰 Ver titulares de hoy analizados por la IA"):
        for t in lista_titulares:
            st.write(f"- {t}")
