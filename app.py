import streamlit as st
from groq import Groq
from gnews import GNews
from twelvedata import TDClient
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(page_title="Bot Híbrido IA en Vivo", page_icon="📈", layout="wide")
st.title("📈 Bot Híbrido en Tiempo Real (XAU/USD Spot + IA)")
st.caption("Datos Spot en vivo (Twelve Data) + Razonamiento IA (Groq) + Filtro RSI + Gestión 1:2")

with st.sidebar:
    st.header("⚙️ Configuración")
    groq_guardada = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    td_guardada = st.secrets.get("TWELVEDATA_API_KEY", "") if hasattr(st, "secrets") else ""

    clave_groq = st.text_input("1. Clave Groq IA (gsk_...):", value=groq_guardada, type="password")
    clave_td = st.text_input("2. Clave Twelve Data (Precios):", value=td_guardada, type="password")

    activo = st.selectbox(
        "Selecciona el activo Spot:",
        ["XAU/USD (Oro Spot)", "BTC/USD (Bitcoin)", "EUR/USD (Euro/Dólar)"]
    )
    temporalidad = st.selectbox(
        "Temporalidad del gráfico:",
        ["5min (Intradía 5 min)", "15min (Intradía 15 min)", "1h (1 Hora)", "1day (Diario)"]
    )

    st.divider()
    modo_vivo = st.toggle("🔄 Auto-actualizar cada 2 min", value=False)
    ejecutar_manual = st.button("🚀 Analizar en Tiempo Real", use_container_width=True)

simbolo = activo.split(" ")[0]
nombre_busqueda = activo.split("(")[1].replace(")", "")
intervalo = temporalidad.split(" ")[0]

@st.cache_data(ttl=900, show_spinner=False)
def obtener_sentimiento_ia(api_key, nombre, sim):
    cliente_ia = Groq(api_key=api_key)
    gn = GNews(language='en', country='US', period='1d', max_results=5)
    noticias = gn.get_news(f"{nombre} price market")

    titulares_texto = ""
    lista_titulares = []
    for i, item in enumerate(noticias, 1):
        titulo = item.get('title', '')
        if titulo:
            titulares_texto += f"{i}. {titulo}\n"
            lista_titulares.append(titulo)

    prompt = f"""
    Actúa como un analista cuantitativo experto en {nombre} ({sim}).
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
        return None, 0.0, "Error de conexión con Groq", []

    coincidencia = re.search(r"PUNTAJE:\s*([-+]?\d*\.\d+|\d+)", respuesta_ia)
    sentimiento = float(coincidencia.group(1)) if coincidencia else 0.0

    razon_match = re.search(r"RAZON:\s*(.*)", respuesta_ia)
    razon = razon_match.group(1) if razon_match else respuesta_ia

    return modelo_usado, sentimiento, razon, lista_titulares

def descargar_velas_tiempo_real(sim, interv, api_key):
    try:
        td = TDClient(apikey=api_key)
        ts = td.time_series(symbol=sim, interval=interv, outputsize=100)
        df = ts.as_pandas()
        if df is None or df.empty:
            return pd.DataFrame(), "No se recibieron datos de Twelve Data."
        df = df.sort_index()
        return df, None
    except Exception as e:
        return pd.DataFrame(), str(e)

def mostrar_boton_senal(tipo, titulo, subtitulo, detalles=""):
    if tipo == "COMPRA":
        bg_color, text_color = "#0066FF", "#FFFFFF"
    elif tipo == "VENTA":
        bg_color, text_color = "#00A859", "#FFFFFF"
    else:
        bg_color, text_color = "#FFC107", "#111111"

    st.markdown(
        f"""
        <div style="
            background-color: {bg_color};
            color: {text_color};
            padding: 20px 25px;
            border-radius: 12px;
            text-align: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
            margin: 15px 0;
        ">
            <div style="font-size: 26px; font-weight: 800; letter-spacing: 0.5px;">{titulo}</div>
            <div style="font-size: 16px; margin-top: 6px; font-weight: 500;">{subtitulo}</div>
            <div style="font-size: 15px; margin-top: 10px; font-weight: 700;">{detalles}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

if ejecutar_manual or modo_vivo:
    if not clave_groq.strip() or not clave_td.strip():
        st.warning("⚠️ Ingresa tanto tu clave de Groq como tu clave gratuita de Twelve Data en la barra izquierda.")
        st.stop()

    hora_rd = datetime.now(ZoneInfo("America/Santo_Domingo")).strftime("%I:%M:%S %p")
    st.caption(f"🕒 **Última lectura en vivo:** `{hora_rd}` (Hora RD) | {'🔄 Auto-actualización activa (cada 2 min)' if modo_vivo else 'Modo manual'}")

    with st.spinner(f"Conectando en tiempo real con {simbolo} ({intervalo})..."):
        df, error_td = descargar_velas_tiempo_real(simbolo, intervalo, clave_td.strip())
        if error_td or df.empty:
            st.error(f"⚠️ Error de Twelve Data: {error_td}")
            st.stop()

        modelo_usado, sentimiento, razon, lista_titulares = obtener_sentimiento_ia(
            clave_groq.strip(), nombre_busqueda, simbolo
        )
        if not modelo_usado:
            st.error("⚠️ No se pudo conectar con Groq. Revisa tu clave.")
            st.stop()

        df['Media_Rapida'] = df['close'].rolling(9).mean()
        df['Media_Lenta'] = df['close'].rolling(21).mean()

        delta = df['close'].diff()
        ganancia = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        perdida = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = ganancia / perdida
        df['RSI'] = 100 - (100 / (1 + rs))

        precio = float(df['close'].iloc[-1])
        rsi_actual = float(df['RSI'].iloc[-1])
        alcista = float(df['Media_Rapida'].iloc[-1]) > float(df['Media_Lenta'].iloc[-1])

        df_grafico = df.tail(80)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precio Spot en Vivo", f"${precio:,.2f} USD")
    col2.metric(f"Tendencia ({intervalo})", "ALCISTA 📈" if alcista else "BAJISTA 📉")
    col3.metric("Sentimiento IA", f"{sentimiento:+.2f}")
    col4.metric("RSI (14)", f"{rsi_actual:.1f}")

    st.info(f"**Análisis de la IA ({modelo_usado}):** {razon}")

    riesgo = 0.0025 if intervalo in ["5min", "15min", "1h"] else 0.015
    beneficio = riesgo * 2

    if alcista and sentimiento >= 0.30:
        if rsi_actual >= 70:
            mostrar_boton_senal(
                "ESPERAR",
                "⏳ ESPERAR (SOBRECOMPRA)",
                f"Tendencia y noticias alcistas, pero el RSI ({rsi_actual:.1f}) está muy alto. Espera un retroceso."
            )
        else:
            sl = precio * (1 - riesgo)
            tp = precio * (1 + beneficio)
            mostrar_boton_senal(
                "COMPRA",
                "🔵 ENTRAR A COMPRAR (LONG)",
                "Tendencia alcista + Sentimiento positivo + RSI saludable",
                f"Entrada: ${precio:,.2f}  |  Stop-Loss: ${sl:,.2f}  |  Take-Profit: ${tp:,.2f}"
            )
    elif not alcista and sentimiento <= -0.30:
        if rsi_actual <= 30:
            mostrar_boton_senal(
                "ESPERAR",
                "⏳ ESPERAR (SOBREVENTA)",
                f"Tendencia y noticias bajistas, pero el RSI ({rsi_actual:.1f}) está sobrevendido. Riesgo de rebote."
            )
        else:
            sl = precio * (1 + riesgo)
            tp = precio * (1 - beneficio)
            mostrar_boton_senal(
                "VENTA",
                "🟢 ENTRAR A VENDER (SHORT)",
                "Tendencia bajista + Sentimiento negativo + RSI saludable",
                f"Entrada: ${precio:,.2f}  |  Stop-Loss: ${sl:,.2f}  |  Take-Profit: ${tp:,.2f}"
            )
    else:
        mostrar_boton_senal(
            "ESPERAR",
            "🟡 ESPERAR — SIN SEÑAL CLARA",
            "Se requiere alineación entre la tendencia matemática y un sentimiento fuerte (±0.30)."
        )

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.7, 0.3])

    fig.add_trace(go.Candlestick(
        x=df_grafico.index,
        open=df_grafico['open'], high=df_grafico['high'],
        low=df_grafico['low'], close=df_grafico['close'],
        name="Velas Spot"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_grafico.index, y=df_grafico['Media_Rapida'], name="EMA 9", line=dict(color='#2ca02c', width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_grafico.index, y=df_grafico['Media_Lenta'], name="EMA 21", line=dict(color='#ff7f0e', width=1.5)), row=1, col=1)

    fig.add_trace(go.Scatter(x=df_grafico.index, y=df_grafico['RSI'], name="RSI (14)", line=dict(color='#9467bd', width=2)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    fig.update_layout(
        title=f"Gráfico Spot en Vivo ({intervalo}) + RSI - {activo}",
        yaxis_title="Precio Spot (USD)",
        yaxis2_title="RSI",
        xaxis_rangeslider_visible=False,
        height=650
    )
    st.plotly_chart(fig, use_container_width=True)

       with st.expander("📰 Ver titulares de hoy analizados por la IA"):
        for t in lista_titulares:
            st.write(f"- {t}")

    if modo_vivo:
        time.sleep(120)
        st.rerun()
