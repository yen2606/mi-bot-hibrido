import time
import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from twelvedata import TDClient
from gnews import GNews
from groq import Groq

st.set_page_config(
    page_title="Bot Hibrido en Tiempo Real (XAU/USD Spot + IA)",
    page_icon="📈",
    layout="wide"
)

st.sidebar.header("⚙️ Configuracion")

groq_default = st.secrets.get("GROQ_API_KEY", "") if "GROQ_API_KEY" in st.secrets else ""
td_default = st.secrets.get("TWELVEDATA_API_KEY", "") if "TWELVEDATA_API_KEY" in st.secrets else ""

clave_groq = st.sidebar.text_input("1. Clave Groq IA (gsk_...):", value=groq_default, type="password")
clave_td = st.sidebar.text_input("2. Clave Twelve Data:", value=td_default, type="password")

activos = {
    "XAU/USD (Oro Spot)": ("XAU/USD", "Gold"),
    "BTC/USD (Bitcoin)": ("BTC/USD", "Bitcoin"),
    "EUR/USD (Euro/Dolar)": ("EUR/USD", "EUR USD")
}
seleccion_activo = st.sidebar.selectbox("Activo Spot:", list(activos.keys()))
simbolo, nombre = activos[seleccion_activo]

temporalidades = {
    "5min (5 min)": "5min",
    "15min (15 min)": "15min",
    "1h (1 hora)": "1h"
}
seleccion_tf = st.sidebar.selectbox("Temporalidad:", list(temporalidades.keys()))
intervalo = temporalidades[seleccion_tf]

auto_refresh = st.sidebar.toggle("⚡ Actualizar precio en vivo (60s)", value=True)
if st.sidebar.button("🔎 Analizar Ahora"):
    st.cache_data.clear()

@st.cache_data(ttl=600, show_spinner=False)
def analizar_ia(api_key, nombre_activo, simbolo_activo):
    if not api_key:
        return "Sin clave", 0.0, "Ingresa tu API Key de Groq en la barra lateral.", []

    try:
        ia = Groq(api_key=api_key)
        excluidos = ("whisper", "orpheus", "playai", "guard", "tts", "audio", "vision")
        disponibles = [
            m.id for m in ia.models.list().data
            if not any(x in m.id.lower() for x in excluidos)
        ]
        modelo_elegido = next(
            (m for m in disponibles if "llama" in m.lower()),
            disponibles[0]
        )

        gn = GNews(language="en", country="US", period="1d", max_results=8)
        noticias = gn.get_news(f"{nombre_activo} {simbolo_activo} price Federal Reserve USD")
        if not noticias:
            gn = GNews(language="en", country="US", period="2d", max_results=8)
            noticias = gn.get_news(f"{nombre_activo} Federal Reserve interest rates market")

        titulares = [n["title"] for n in noticias] if noticias else ["No hay titulares macroeconomicos recientes."]
        texto_titulares = "\n".join([f"- {t}" for t in titulares])

        prompt = (
            f"Eres un analista cuantitativo financiero. NO necesitas acceso a internet ni precios en tiempo real. "
            f"Evalua el sentimiento fundamental para {nombre_activo} ({simbolo_activo}) basandote EXCLUSIVAMENTE en estos titulares:\n\n"
            f"{texto_titulares}\n\n"
            "Reglas: Si favorecen subida del activo, sentimiento positivo (+0.30 a +1.00). "
            "Si perjudican al activo, sentimiento negativo (-0.30 a -1.00). Si son neutrales, cercano a 0.00. "
            'Responde UNICAMENTE con JSON valido: {"sentimiento": -0.45, "razon": "Explicacion breve en espanol"}'
        )

        respuesta = ia.chat.completions.create(
            model=modelo_elegido,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1000
        )

        contenido = respuesta.choices[0].message.content.strip()
        contenido_limpio = re.sub(r"<think>.*?</think>", "", contenido, flags=re.DOTALL).strip()

        match = re.search(r"\{.*\}", contenido_limpio, re.DOTALL)
        if match:
            datos = json.loads(match.group())
            return (
                modelo_elegido,
                float(datos.get("sentimiento", 0.0)),
                datos.get("razon", "Analisis completado."),
                titulares
            )

        return modelo_elegido, 0.0, f"Respuesta sin JSON: {contenido_limpio[:80]}", titulares

    except Exception as e:
        return "Error IA", 0.0, f"Aviso API Groq: {str(e)[:100]}", []

@st.cache_data(ttl=180, show_spinner=False)
def descargar_velas_cacheadas(api_key, simbolo_activo, tf):
    td = TDClient(apikey=api_key)
    ts = td.time_series(symbol=simbolo_activo, interval=tf, outputsize=80).as_pandas()
    if ts is None or ts.empty:
        return None
    df = ts.iloc[::-1].copy()
    df.index = pd.to_datetime(df.index)
    return df

def obtener_datos_mercado(api_key, simbolo_activo, tf):
    if not api_key:
        return None, None, "Falta API Key de Twelve Data."

    try:
        df_base = descargar_velas_cacheadas(api_key, simbolo_activo, tf)
        if df_base is None:
            return None, None, "No se recibieron velas de Twelve Data."

        df = df_base.copy()
        td = TDClient(apikey=api_key)

        try:
            precio_vivo_resp = td.price(symbol=simbolo_activo).as_json()
            precio_vivo = float(precio_vivo_resp["price"])
            df.iloc[-1, df.columns.get_loc("close")] = precio_vivo
            if precio_vivo > df["high"].iloc[-1]:
                df.iloc[-1, df.columns.get_loc("high")] = precio_vivo
            if precio_vivo < df["low"].iloc[-1]:
                df.iloc[-1, df.columns.get_loc("low")] = precio_vivo
        except Exception:
            precio_vivo = float(df["close"].iloc[-1])

        df["EMA9"] = df["close"].ewm(span=9, adjust=False).mean()
        df["EMA21"] = df["close"].ewm(span=21, adjust=False).mean()

        delta = df["close"].diff()
        ganancia = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        perdida = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rs = ganancia / perdida
        df["RSI"] = 100 - (100 / (1 + rs))

        return df, precio_vivo, None

    except Exception as e:
        mensaje_err = str(e)
        if "credits" in mensaje_err.lower() or "limit" in mensaje_err.lower() or "429" in mensaje_err:
            return None, None, "⏳ Limite diario gratuito de Twelve Data (800 creditos) alcanzado. Se reinicia a las 8:00 PM RD (00:00 UTC)."
        return None, None, f"⚠️ Aviso de Twelve Data: {mensaje_err[:150]}"

rd_tz = ZoneInfo("America/Santo_Domingo")
hora_rd = datetime.now(rd_tz).strftime("%I:%M:%S %p")

st.title(f"📈 Bot Hibrido en Tiempo Real ({simbolo} Spot + IA)")
st.caption(f"⚡ Tick en vivo: **{hora_rd}** (Hora RD) | Velas cada 3 min • Precio cada 60s")

if not clave_td:
    st.warning("👈 Ingresa tu clave de **Twelve Data** en la barra lateral para cargar el grafico en vivo.")
    st.stop()

df, precio_actual, error_mercado = obtener_datos_mercado(clave_td.strip(), simbolo, intervalo)

if error_mercado or df is None:
    st.warning(error_mercado or "No se pudieron obtener datos de mercado en este momento.")
    st.stop()

mod, sent, razon, titulares = analizar_ia(clave_groq.strip(), nombre, simbolo)

ema9_actual = df["EMA9"].iloc[-1]
ema21_actual = df["EMA21"].iloc[-1]
rsi_actual = df["RSI"].iloc[-1]
tendencia_alcista = ema9_actual > ema21_actual

col1, col2, col3, col4 = st.columns(4)
col1.metric("Precio Spot Vivo", f"${precio_actual:,.2f}")
col2.metric(f"Tendencia ({intervalo})", "ALCISTA 📈" if tendencia_alcista else "BAJISTA 📉")
col3.metric("Sentimiento IA", f"{sent:+.2f}")
col4.metric("RSI (14)", f"{rsi_actual:.1f}")

st.info(f"**IA ({mod}):** {razon}")

if tendencia_alcista and sent >= 0.30 and rsi_actual < 70:
    sl = precio_actual * (1 - 0.0025)
    tp = precio_actual * (1 + 0.0050)
    st.info(
        f"🔵 **ENTRAR A COMPRAR (LONG)** — Alineacion alcista confirmada | "
        f"**Entrada:** `${precio_actual:,.2f}` | **SL (0.25%):** `${sl:,.2f}` | **TP (0.50%):** `${tp:,.2f}`"
    )
elif (not tendencia_alcista) and sent <= -0.30 and rsi_actual > 30:
    sl = precio_actual * (1 + 0.0025)
    tp = precio_actual * (1 - 0.0050)
    st.success(
        f"🟢 **ENTRAR A VENDER (SHORT)** — Alineacion bajista confirmada | "
        f"**Entrada:** `${precio_actual:,.2f}` | **SL (0.25%):** `${sl:,.2f}` | **TP (0.50%):** `${tp:,.2f}`"
    )
else:
    st.warning("🟡 **ESPERAR — SIN SENAL CLARA** — Esperando alineacion de tendencia, RSI y sentimiento (±0.30)")

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    row_heights=[0.72, 0.28]
)

velas = go.Candlestick(
    x=df.index,
    open=df['open'],
    high=df['high'],
    low=df['low'],
    close=df['close'],
    name='Spot'
)
fig.add_trace(velas, row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df['EMA9'], line=dict(color='#2962FF', width=1.5), name='EMA 9'), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df['EMA21'], line=dict(color='#FF6D00', width=1.5), name='EMA 21'), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], line=dict(color='#7E57C2', width=1.5), name='RSI'), row=2, col=1)
fig.add_hline(y=70, line_dash='dash', line_color='red', row=2, col=1)
fig.add_hline(y=30, line_dash='dash', line_color='green', row=2, col=1)

fig.update_layout(
    height=560,
    xaxis_rangeslider_visible=False,
    margin=dict(l=10, r=10, t=20, b=10)
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("📰 Ver titulares analizados por Groq IA"):
    for t in titulares:
        st.write(f"- {t}")

if auto_refresh:
    time.sleep(60)
    st.rerun()

