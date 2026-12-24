import streamlit as st
from groq import Groq
from gnews import GNews
from twelvedata import TDClient
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re, time
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(page_title="Bot Híbrido IA en Vivo", page_icon="📈", layout="wide")
st.title("📈 Bot Híbrido en Tiempo Real (XAU/USD Spot + IA)")

with st.sidebar:
    st.header("⚙️ Configuración")
    clave_groq = st.text_input("1. Clave Groq IA (gsk_...):", value=st.secrets.get("GROQ_API_KEY", ""), type="password")
    clave_td = st.text_input("2. Clave Twelve Data:", value=st.secrets.get("TWELVEDATA_API_KEY", ""), type="password")
    activo = st.selectbox("Activo Spot:", ["XAU/USD (Oro Spot)", "BTC/USD (Bitcoin)", "EUR/USD (Euro/Dólar)"])
    temporalidad = st.selectbox("Temporalidad:", ["5min (5 min)", "15min (15 min)", "1h (1 Hora)", "1day (Diario)"])
    st.divider()
    modo_vivo = st.toggle("⚡ Actualizar vela en vivo (30s)", value=False)
    ejecutar = st.button("🚀 Analizar Ahora", use_container_width=True)

simbolo = activo.split(" ")[0]
nombre = activo.split("(")[1].replace(")", "")
intervalo = temporalidad.split(" ")[0]

@st.cache_data(ttl=900, show_spinner=False)
def analizar_ia(api_key, nom, sim):
    ia = Groq(api_key=api_key)
    noticias = GNews(language='en', country='US', period='1d', max_results=5).get_news(f"{nom} price market")
    titulares = [n['title'] for n in noticias if 'title' in n]
    texto = "\n".join([f"{i+1}. {t}" for i, t in enumerate(titulares)])
    prompt = f"Analista de {nom} ({sim}). Evalúa hoy:\n{texto}\nResponde SOLO 2 líneas:\nPUNTAJE: [-1.00 a +1.00]\nRAZON: [frase corta en español]"
    mods = [m.id for m in ia.models.list().data if any(p in m.id.lower() for p in ["llama", "qwen", "gemma", "deepseek"]) and "guard" not in m.id.lower()]
    for mod in mods:
        try:
            resp = ia.chat.completions.create(messages=[{"role": "user", "content": prompt}], model=mod).choices[0].message.content
            p = re.search(r"PUNTAJE:\s*([-+]?\d*\.\d+|\d+)", resp)
            r = re.search(r"RAZON:\s*(.*)", resp)
            return mod, (float(p.group(1)) if p else 0.0), (r.group(1) if r else resp), titulares
        except Exception:
            continue
    return None, 0.0, "Error en Groq", []

@st.cache_data(ttl=60, show_spinner=False)
def velas_base(sim, interv, api_key):
    df = TDClient(apikey=api_key).time_series(symbol=sim, interval=interv, outputsize=100).as_pandas()
    return df.sort_index() if df is not None and not df.empty else pd.DataFrame()

def vela_viva(sim, interv, api_key):
    try:
        df = velas_base(sim, interv, api_key).copy()
        if df.empty: return pd.DataFrame(), "Sin datos de velas"
        pv = float(TDClient(apikey=api_key).price(symbol=sim).as_json()["price"])
        idx = df.index[-1]
        df.loc[idx, 'close'] = pv
        df.loc[idx, 'high'] = max(df.loc[idx, 'high'], pv)
        df.loc[idx, 'low'] = min(df.loc[idx, 'low'], pv)
        return df, None
    except Exception as e:
        return pd.DataFrame(), str(e)

def boton_senal(color, txt_color, titulo, sub, det=""):
    st.markdown(f'<div style="background:{color};color:{txt_color};padding:18px;border-radius:12px;text-align:center;margin:12px 0"><div style="font-size:24px;font-weight:800">{titulo}</div><div style="font-size:15px;margin-top:4px">{sub}</div><div style="font-size:15px;margin-top:8px;font-weight:700">{det}</div></div>', unsafe_allow_html=True)

if ejecutar or modo_vivo:
    if not clave_groq.strip() or not clave_td.strip():
        st.warning("⚠️ Ingresa ambas claves en la barra izquierda.")
        st.stop()

    hora_rd = datetime.now(ZoneInfo("America/Santo_Domingo")).strftime("%I:%M:%S %p")
    st.caption(f"⚡ **Tick en vivo:** `{hora_rd}` (Hora RD) | {'🔄 Actualizando cada 30s' if modo_vivo else 'Manual'}")

    df, err = vela_viva(simbolo, intervalo, clave_td.strip())
    if err or df.empty:
        st.error(f"⚠️ Error Twelve Data: {err}")
        st.stop()

    mod, sent, razon, titulares = analizar_ia(clave_groq.strip(), nombre, simbolo)
    if not mod:
        st.error("⚠️ Error al conectar con Groq.")
        st.stop()

    df['EMA9'] = df['close'].rolling(9).mean()
    df['EMA21'] = df['close'].rolling(21).mean()
    d = df['close'].diff()
    df['RSI'] = 100 - (100 / (1 + (d.where(d > 0, 0).rolling(14).mean() / (-d.where(d < 0, 0)).rolling(14).mean())))

    precio, rsi = float(df['close'].iloc[-1]), float(df['RSI'].iloc[-1])
    alcista = float(df['EMA9'].iloc[-1]) > float(df['EMA21'].iloc[-1])
    df_g = df.tail(80)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precio Spot Vivo", f"${precio:,.2f}")
    c2.metric(f"Tendencia ({intervalo})", "ALCISTA 📈" if alcista else "BAJISTA 📉")
    c3.metric("Sentimiento IA", f"{sent:+.2f}")
    c4.metric("RSI (14)", f"{rsi:.1f}")
    st.info(f"**IA ({mod}):** {razon}")

    riesgo = 0.0025 if intervalo in ["5min", "15min", "1h"] else 0.015
    if alcista and sent >= 0.30 and rsi < 70:
        boton_senal("#0066FF", "#FFF", "🔵 ENTRAR A COMPRAR (LONG)", "Tendencia + Noticias + RSI alineados", f"Entrada: ${precio:,.2f} | SL: ${precio*(1-riesgo):,.2f} | TP: ${precio*(1+riesgo*2):,.2f}")
    elif not alcista and sent <= -0.30 and rsi > 30:
        boton_senal("#00A859", "#FFF", "🟢 ENTRAR A VENDER (SHORT)", "Tendencia + Noticias + RSI alineados", f"Entrada: ${precio:,.2f} | SL: ${precio*(1+riesgo):,.2f} | TP: ${precio*(1-riesgo*2):,.2f}")
    else:
        boton_senal("#FFC107", "#111", "🟡 ESPERAR — SIN SEÑAL CLARA", "Esperando alineación de tendencia, RSI y sentimiento (±0.30)")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.7, 0.3])
    fig.add_trace(go.Candlestick(x=df_g.index, open=df_g['open'], high=df_g['high'], low=df_g['low'], close=df_g['close'], name="Spot"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_g.index, y=df_g['EMA9'], name="EMA 9", line=dict(color='#2ca02c')), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_g.index, y=df_g['EMA21'], name="EMA 21", line=dict(color='#ff7f0e')), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_g.index, y=df_g['RSI'], name="RSI", line=dict(color='#9467bd')), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, height=620)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📰 Titulares analizados"):
        for t in titulares: st.write(f"- {t}")

    if modo_vivo:
        time.sleep(30)
        st.rerun()
