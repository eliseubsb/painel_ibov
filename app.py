import os
import io
import re
import zipfile
import requests
import streamlit as st
import pandas as pd
import numpy as np
from pypdf import PdfReader
from scipy.stats import norm
from scipy.optimize import brentq
import plotly.graph_objects as go
import yfinance as yf

st.set_page_config(page_title="Terminal Gamma IBOV / WIN", page_icon="🇧🇷", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .stApp { background-color: #090C10; color: #E2E8F0; }
    label[data-testid="stWidgetLabel"] p { color: #E2E8F0 !important; font-weight: 600 !important; }
    .kpi-card {
        background-color: #11161D;
        border: 1px solid #232A34;
        border-radius: 8px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-title { color: #8B949E; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-main { color: #FFFFFF; font-size: 1.50rem; font-weight: 800; margin: 4px 0; }
    .kpi-pill { display: inline-block; background-color: #1B2838; color: #58A6FF; padding: 3px 10px; border-radius: 12px; font-size: 0.80rem; font-weight: 600; }
    .kpi-pill-green { background-color: #122B22; color: #3FB950; }
    .kpi-pill-red { background-color: #2D1619; color: #F85149; }
</style>
""", unsafe_allow_html=True)

ATIVOS_IBOV = {
    "VALE3":  {"yf": "VALE3.SA",  "setor": "Commodities", "spot_fb": 58.50,  "peso": 0.14, "iv_base": 0.28},
    "PETR4":  {"yf": "PETR4.SA",  "setor": "Commodities", "spot_fb": 37.80,  "peso": 0.13, "iv_base": 0.30},
    "ITUB4":  {"yf": "ITUB4.SA",  "setor": "Bancos",      "spot_fb": 38.50,  "peso": 0.11, "iv_base": 0.25},
    "BBDC4":  {"yf": "BBDC4.SA",  "setor": "Bancos",      "spot_fb": 15.20,  "peso": 0.06, "iv_base": 0.31},
    "B3SA3":  {"yf": "B3SA3.SA",  "setor": "Bancos",      "spot_fb": 12.80,  "peso": 0.06, "iv_base": 0.34},
    "BPAC11": {"yf": "BPAC11.SA", "setor": "Bancos",      "spot_fb": 36.00,  "peso": 0.05, "iv_base": 0.33},
    "BBAS3":  {"yf": "BBAS3.SA",  "setor": "Bancos",      "spot_fb": 28.40,  "peso": 0.05, "iv_base": 0.26},
    "ELET3":  {"yf": "ELET3.SA",  "setor": "Energia/Ind", "spot_fb": 41.20,  "peso": 0.05, "iv_base": 0.27},
    "WEGE3":  {"yf": "WEGE3.SA",  "setor": "Energia/Ind", "spot_fb": 52.00,  "peso": 0.05, "iv_base": 0.26},
    "ABEV3":  {"yf": "ABEV3.SA",  "setor": "Energia/Ind", "spot_fb": 12.90,  "peso": 0.04, "iv_base": 0.22},
    "BOVA11": {"yf": "BOVA11.SA", "setor": "ETF Indice",  "spot_fb": 161.00, "peso": 0.26, "iv_base": 0.21},
}

def preco_bs(S, K, T, r, sigma, tipo):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if tipo == "Call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def calcular_gregas_completas(premio, S, K, T, r, tipo, iv_fallback):
    T = max(T, 1e-4)
    try:
        iv = brentq(lambda x: preco_bs(S, K, T, r, x, tipo) - premio, 0.05, 2.5, maxiter=40)
    except Exception:
        iv = iv_fallback
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (S * iv * np.sqrt(T))
    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
    vanna = -pdf_d1 * (d2 / iv)
    return iv, delta, gamma, vanna
def inferir_tipo_b3(ticker, col_tipo=""):
    t = str(col_tipo).upper().strip()
    if "CALL" in t or t == "C" or t == "070":
        return "Call"
    if "PUT" in t or t == "P" or t == "080":
        return "Put"
    tk_clean = str(ticker).upper().strip()
    if len(tk_clean) >= 5 and tk_clean[4] in "ABCDEFGHIJKL":
        return "Call"
    if len(tk_clean) >= 5 and tk_clean[4] in "MNOPQRSTUVWX":
        return "Put"
    return "Call"

@st.cache_data(ttl=180)
def buscar_cotacoes():
    spots = {}
    token_brapi = st.secrets.get("BRAPI_TOKEN", "").strip()
    base_brapi = "/".join(["https://brapi.dev", "api", "quote"])

    if token_brapi:
        for ticker in ATIVOS_IBOV.keys():
            try:
                r = requests.get(f"{base_brapi}/{ticker}?token={token_brapi}", timeout=5)
                if r.status_code == 200:
                    res = r.json().get("results", [])
                    if res and float(res[0].get("regularMarketPrice") or 0) > 0:
                        spots[ticker] = float(res[0]["regularMarketPrice"])
            except Exception:
                pass

    for ticker, cfg in ATIVOS_IBOV.items():
        if ticker not in spots:
            try:
                hist = yf.Ticker(cfg["yf"]).history(period="1d")
                spots[ticker] = float(hist["Close"].iloc[-1]) if not hist.empty else cfg["spot_fb"]
            except Exception:
                spots[ticker] = cfg["spot_fb"]

    ibov_pts = 165000.0
    if token_brapi:
        try:
            r = requests.get(f"{base_brapi}/^BVSP?token={token_brapi}", timeout=5)
            if r.status_code == 200:
                res = r.json().get("results", [])
                if res and float(res[0].get("regularMarketPrice") or 0) > 50000:
                    return spots, float(res[0]["regularMarketPrice"])
        except Exception:
            pass
    try:
        hist_idx = yf.Ticker("^BVSP").history(period="1d")
        if not hist_idx.empty and float(hist_idx["Close"].iloc[-1]) > 50000:
            ibov_pts = float(hist_idx["Close"].iloc[-1])
    except Exception:
        pass
    return spots, ibov_pts

def formatar_valor_fin(val_milhoes):
    val_reais = val_milhoes * 1e6
    if abs(val_reais) >= 1e6:
        return f"{val_milhoes:+.2f}M".replace(".", ",")
    elif abs(val_reais) >= 1e3:
        return f"{val_reais / 1e3:+.1f}K".replace(".", ",")
    return f"{val_reais:+.0f}"
def processar_arquivo_b3_ibov(arquivo_up, spots_live, ibov_auto, taxa_selic):
    registros = list()
    spots_fech = dict()
    nome_arq = arquivo_up.name.upper()
    mapa_prefixo = {k[:4]: k for k in ATIVOS_IBOV.keys()}
    hoje = pd.Timestamp.today().normalize()
    data_arq = hoje.strftime("%d/%m/%Y")

    if nome_arq.endswith(".ZIP"):
        with zipfile.ZipFile(io.BytesIO(arquivo_up.read())) as z:
            nome_txt = [f for f in z.namelist() if f.upper().endswith(".TXT")][0]
            linhas = z.open(nome_txt).read().decode("latin1").splitlines()

        for linha in linhas:
            if linha.startswith("00"):
                raw_dt = linha[23:31]
                data_arq = f"{raw_dt[6:8]}/{raw_dt[4:6]}/{raw_dt[0:4]}"
            if not linha.startswith("01"):
                continue
            ticker = linha[12:24].strip()
            tp_merc = linha[24:27].strip()
            preco_fech = int(linha[108:121]) / 100.0
            vol_contratos = int(linha[152:170])
            strike = int(linha[188:201]) / 100.0
            vencimento = linha[202:210].strip()

            if tp_merc == "010" and ticker in ATIVOS_IBOV:
                spots_fech[ticker] = preco_fech

            pref = ticker[:4]
            if tp_merc in ("070", "080") and pref in mapa_prefixo:
                ativo_real = mapa_prefixo[pref]
                registros.append({
                    "Ativo": ativo_real, "Tipo": "Call" if tp_merc == "070" else "Put",
                    "Strike": strike, "Vencimento": pd.to_datetime(vencimento, format="%Y%m%d"),
                    "Premio_Fech": max(preco_fech, 0.01), "OI_Abs": max(vol_contratos, 1), "Volume_Dia": vol_contratos
                })
        fonte_label = f"B3 Oficial ZIP ({data_arq})"

    elif nome_arq.endswith(".CSV"):
        texto_csv = arquivo_up.read().decode("latin1", errors="ignore")
        sep_csv = ";" if texto_csv.count(";") >= texto_csv.count(",") else ","
        linhas_csv = texto_csv.splitlines()
        skip_rows = 0
        for idx_l, l_txt in enumerate(linhas_csv[:15]):
            l_up = l_txt.upper()
            if ("TICKER" in l_up or "CODIGO" in l_up or "INSTRUMENTO" in l_up) and ("STRIKE" in l_up or "EXERCICIO" in l_up):
                skip_rows = idx_l
                break
        df_csv = pd.read_csv(io.StringIO(texto_csv), sep=sep_csv, skiprows=skip_rows, decimal=",")
        df_csv.columns = [str(c).strip().upper() for c in df_csv.columns]

        col_tk = next((c for c in df_csv.columns if any(k in c for k in ("TICKER", "CODIGO", "INSTRUMENTO", "PAPEL", "SERIE"))), None)
        col_st = next((c for c in df_csv.columns if any(k in c for k in ("STRIKE", "EXERCICIO"))), None)
        col_tp = next((c for c in df_csv.columns if any(k in c for k in ("TIPO", "OPCAO", "SIDE"))), "")
        col_oi = next((c for c in df_csv.columns if any(k in c for k in ("ABERTO", "OPEN", "CONTRATOS", "QUANTIDADE", "VOLUME", "OI"))), None)
        col_pr = next((c for c in df_csv.columns if any(k in c for k in ("FECHAMENTO", "ULTIMO", "PREMIO", "AJUSTE", "PRECO"))), None)
        col_vc = next((c for c in df_csv.columns if any(k in c for k in ("VENCIMENTO", "EXPIRACAO", "DATA_VENC"))), None)

        if col_tk and col_st:
            for _, row in df_csv.iterrows():
                tk = str(row[col_tk]).strip().upper()
                pref = tk[:4]
                if pref not in mapa_prefixo:
                    continue
                try:
                    strike = float(str(row[col_st]).replace(".", "").replace(",", ".")) if "," in str(row[col_st]) else float(row[col_st])
                except Exception:
                    continue
                vol = 10
                if col_oi and pd.notna(row[col_oi]):
                    try:
                        vol = int(float(str(row[col_oi]).replace(".", "").replace(",", ".")))
                    except Exception:
                        vol = 10
                premio = 0.5
                if col_pr and pd.notna(row[col_pr]):
                    try:
                        premio = max(float(str(row[col_pr]).replace(".", "").replace(",", ".")), 0.01)
                    except Exception:
                        premio = 0.5
                venc_dt = hoje + pd.Timedelta(days=15)
                if col_vc and pd.notna(row[col_vc]):
                    try:
                        venc_dt = pd.to_datetime(str(row[col_vc]).strip(), dayfirst=True)
                    except Exception:
                        pass
                registros.append({
                    "Ativo": mapa_prefixo[pref], "Tipo": inferir_tipo_b3(tk, row[col_tp] if col_tp else ""),
                    "Strike": strike, "Vencimento": venc_dt,
                    "Premio_Fech": premio, "OI_Abs": max(vol, 1), "Volume_Dia": vol
                })
        fonte_label = f"B3 Oficial CSV ({data_arq})"
    elif nome_arq.endswith(".PDF"):
        reader = PdfReader(io.BytesIO(arquivo_up.read()))
        texto_pdf = "\n".join(page.extract_text() or "" for page in reader.pages)
        padrao_opt = re.compile(r"\b([A-Z]{4}[A-X]\d{1,3})\b[^\n]*?(\d{1,4}[.,]\d{2})[^\n]*?(\d[\d.]*)")
        for match in padrao_opt.finditer(texto_pdf.upper()):
            tk = match.group(1)
            pref = tk[:4]
            if pref not in mapa_prefixo:
                continue
            try:
                strike = float(match.group(2).replace(".", "").replace(",", ".")) if "," in match.group(2) else float(match.group(2))
                vol = int(match.group(3).replace(".", ""))
            except Exception:
                continue
            registros.append({
                "Ativo": mapa_prefixo[pref], "Tipo": inferir_tipo_b3(tk),
                "Strike": strike, "Vencimento": hoje + pd.Timedelta(days=15),
                "Premio_Fech": 0.5, "OI_Abs": max(vol, 1), "Volume_Dia": vol
            })
        fonte_label = f"B3 Boletim PDF ({data_arq})"
    else:
        fonte_label = "B3"

    saida = list()
    for r in registros:
        ativo = r["Ativo"]
        spot_f = spots_fech.get(ativo, spots_live.get(ativo, 0))
        spot_a = spots_live.get(ativo, spot_f)
        if spot_f <= 0 or spot_a <= 0:
            continue
        dte = max(int(np.busday_count(hoje.date(), r["Vencimento"].date())), 1)
        T = dte / 252.0
        horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Semanal / Mensal (6-25 DTE)" if dte <= 25 else "Longo Prazo (>25 DTE)")
        dist_pct = ((r["Strike"] / spot_a) - 1.0) * 100.0
        if abs(dist_pct) > 8.5:
            continue
        faixa = round(dist_pct * 2) / 2
        iv, delta, gamma, vanna = calcular_gregas_completas(r["Premio_Fech"], spot_f, r["Strike"], T, taxa_selic, r["Tipo"], ATIVOS_IBOV[ativo]["iv_base"])
        oi = r["OI_Abs"]
        vol_dia = r["Volume_Dia"]
        sinal = 1 if r["Tipo"] == "Call" else -1
        fator_g = gamma * (spot_a ** 2) * 0.01 / 1e6
        fator_d = delta * spot_a / 1e6
        fator_v = vanna * spot_a * 0.01 / 1e6
        saida.append({
            "Ativo": ativo, "Setor": ATIVOS_IBOV[ativo]["setor"], "Spot": spot_a,
            "Tipo": r["Tipo"], "DTE": dte, "Horizonte": horizonte,
            "Faixa_Spot_%": faixa, "OI": oi, "Vol": vol_dia, "IV_%": iv * 100.0,
            "DEX_OI": oi * fator_d, "DEX_Vol": vol_dia * fator_d,
            "GEX_OI": sinal * oi * fator_g, "GEX_Vol": sinal * vol_dia * fator_g,
            "Vanna_OI": oi * fator_v, "Vanna_Vol": vol_dia * fator_v
        })
    return pd.DataFrame(saida), ibov_auto, fonte_label

def carregar_dados(taxa_selic, arquivo_upload=None):
    spots_live, ibov_auto = buscar_cotacoes()
    if arquivo_upload is not None:
        df_up, ib_up, txt_up = processar_arquivo_b3_ibov(arquivo_upload, spots_live, ibov_auto, taxa_selic)
        if not df_up.empty:
            return df_up, ib_up, txt_up

    np.random.seed(42)
    registros = list()
    for ativo, cfg in ATIVOS_IBOV.items():
        spot_atual = spots_live[ativo]
        for dte in (3, 10, 15, 22, 35, 50):
            T = dte / 252.0
            horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Semanal / Mensal (6-25 DTE)" if dte <= 25 else "Longo Prazo (>25 DTE)")
            for m in np.arange(-0.08, 0.085, 0.005):
                strike = round(spot_atual * (1 + m), 2)
                faixa = round(m * 200) / 2
                iv = np.clip(cfg["iv_base"] - 0.32 * m + 0.75 * (m ** 2), 0.13, 0.75)
                liq = np.exp(-20 * (m ** 2)) * (150000 / spot_atual) * cfg["peso"] * 6
                for tipo, mult in (("Call", 1.25 if m >= 0 else 0.55), ("Put", 1.35 if m <= 0 else 0.50)):
                    oi = max(int(np.random.poisson(liq * mult)), 5)
                    vol_dia = int(oi * np.random.uniform(0.20, 1.35) * (2.0 if abs(m) < 0.015 else 0.4))
                    d1 = (np.log(spot_atual / strike) + (taxa_selic + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
                    d2 = d1 - iv * np.sqrt(T)
                    gamma = norm.pdf(d1) / (spot_atual * iv * np.sqrt(T))
                    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
                    vanna = -norm.pdf(d1) * (d2 / iv)
                    sinal = 1 if tipo == "Call" else -1
                    fator_g = gamma * (spot_atual ** 2) * 0.01 / 1e6
                    fator_d = delta * spot_atual / 1e6
                    fator_v = vanna * spot_atual * 0.01 / 1e6
                    registros.append({
                        "Ativo": ativo, "Setor": cfg["setor"], "Spot": spot_atual,
                        "Tipo": tipo, "DTE": dte, "Horizonte": horizonte,
                        "Faixa_Spot_%": faixa, "OI": oi, "Vol": vol_dia, "IV_%": iv * 100,
                        "DEX_OI": oi * fator_d, "DEX_Vol": vol_dia * fator_d,
                        "GEX_OI": sinal * oi * fator_g, "GEX_Vol": sinal * vol_dia * fator_g,
                        "Vanna_OI": oi * fator_v, "Vanna_Vol": vol_dia * fator_v
                    })
    return pd.DataFrame(registros), ibov_auto, "Sintetico + Live"
st.sidebar.header("🇧🇷 Filtros IBOV / WIN")
setores_disp = ["Commodities", "Bancos", "Energia/Ind", "ETF Indice"]
setores_sel = st.sidebar.multiselect("Motores do IBOV:", setores_disp, default=setores_disp)
horizontes = st.sidebar.multiselect("Vencimentos:", ("Curto Prazo (0-5 DTE)", "Semanal / Mensal (6-25 DTE)", "Longo Prazo (>25 DTE)"), default=("Curto Prazo (0-5 DTE)", "Semanal / Mensal (6-25 DTE)"))
ativos_validos = [k for k, v in ATIVOS_IBOV.items() if v["setor"] in setores_sel]
ativos = st.sidebar.multiselect("Ativos:", ativos_validos, default=ativos_validos)
selic = st.sidebar.slider("Selic (% a.a.):", 8.0, 16.0, 12.25, 0.25) / 100.0
if st.sidebar.button("Atualizar Cotacoes"):
    st.cache_data.clear()

with st.expander("📂 Subir Arquivo Oficial da B3 (.ZIP COTAHIST, .CSV ou .PDF Boletim)", expanded=False):
    arq_b3_zip = st.file_uploader("Selecione o .ZIP (COTAHIST), .CSV ou .PDF (Boletim B3):", type=["zip", "csv", "pdf"], key="up_b3_topo")

df_raw, ibov_auto, fonte_txt = carregar_dados(selic, arq_b3_zip)

top1, top2, top3 = st.columns((1.1, 1.1, 2.2))
with top1:
    ibov_input = st.number_input("Cotacao Atual IBOV (Pts)", min_value=50000.0, max_value=300000.0, value=float(round(ibov_auto, 0)), step=100.0)
ibov_ref = ibov_input

df_raw["Faixa_Limpa_%"] = df_raw["Faixa_Spot_%"].round(0)
df_raw["Pontos_IBOV"] = (ibov_ref * (1 + df_raw["Faixa_Limpa_%"] / 100.0)).round(0).astype(int)
df = df_raw[(df_raw["Horizonte"].isin(horizontes)) & (df_raw["Ativo"].isin(ativos)) & (df_raw["Faixa_Limpa_%"].between(-8.0, 8.0))]

if df.empty:
    st.warning("Selecione pelo menos um setor, vencimento e ativo na barra lateral.")
    st.stop()

grp = df.groupby("Pontos_IBOV").agg(
    DEX_OI=("DEX_OI", "sum"), DEX_Vol=("DEX_Vol", "sum"),
    GEX_OI=("GEX_OI", "sum"), GEX_Vol=("GEX_Vol", "sum"),
    Vanna_OI=("Vanna_OI", "sum"), Vanna_Vol=("Vanna_Vol", "sum"),
    OI=("OI", "sum"), Vol=("Vol", "sum")
).sort_index()

net_gex = grp["GEX_OI"].sum()
net_dex = grp["DEX_OI"].sum()
cw_pts = int(df[df["Tipo"] == "Call"].groupby("Pontos_IBOV")["GEX_OI"].sum().idxmax())
pw_pts = int(df[df["Tipo"] == "Put"].groupby("Pontos_IBOV")["GEX_OI"].sum().idxmin())
gf_pts = int(grp["GEX_OI"].abs().idxmin())

with top2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">SPOT IBOV EQUIVALENTE</div>
        <div class="kpi-main">{int(ibov_ref):,} pts</div>
        <span class="kpi-pill kpi-pill-green">Fonte: {fonte_txt}</span>
    </div>
    """.replace(",", "."), unsafe_allow_html=True)

with top3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">NIVEIS INSTITUCIONAIS IBOV (±8% • COMMODITIES + BANCOS + BOVA11)</div>
        <div style="font-size:1.10rem; font-weight:700; color:#F8FAFC; margin-top:8px;">
            Gamma Flip: <span style="color:#00E5FF;">{gf_pts:,} pts</span> &nbsp;|&nbsp;
            Call Wall: <span style="color:#00E676;">{cw_pts:,} pts</span> &nbsp;|&nbsp;
            Put Wall: <span style="color:#FF9100;">{pw_pts:,} pts</span>
        </div>
    </div>
    """.replace(",", "."), unsafe_allow_html=True)

st.write("")

r1, r2, r3 = st.columns(3)
with r1:
    regime_g = "MM LONGO (Estabiliza)" if net_gex >= 0 else "MM CURTO (Acelera)"
    pill_g = "kpi-pill-green" if net_gex >= 0 else "kpi-pill-red"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">MM (GAMA IBOV)</div>
        <div class="kpi-main">{regime_g}</div>
        <span class="kpi-pill {pill_g}">GEX liquido: R$ {net_gex:,.1f} M</span>
    </div>
    """, unsafe_allow_html=True)

with r2:
    regime_d = "ALTISTA (Compra)" if net_dex >= 0 else "BAIXISTA (Venda)"
    pill_d = "kpi-pill-green" if net_dex >= 0 else "kpi-pill-red"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">FLUXO (DELTA IBOV)</div>
        <div class="kpi-main">{regime_d}</div>
        <span class="kpi-pill {pill_d}">DEX liquido: R$ {net_dex:,.1f} M</span>
    </div>
    """, unsafe_allow_html=True)

with r3:
    gex_setor = df.groupby("Setor")["GEX_OI"].sum()
    motor_lider = gex_setor.abs().idxmax()
    val_motor = gex_setor[motor_lider]
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">MOTOR DOMINANTE DO DIA</div>
        <div class="kpi-main">{motor_lider}</div>
        <span class="kpi-pill">GEX Setor: R$ {val_motor:+,.1f} M</span>
    </div>
    """, unsafe_allow_html=True)
st.markdown("### 🎯 ESTRUTURA GAMA & RISCO + MAPA DE PRESSAO TRIPLA (IBOV ±8%)")

y_vals = [f"{p:,}".replace(",", ".") for p in grp.index]
spot_idx = int(np.abs(grp.index - ibov_ref).argmin())
spot_txt = f"IBOV: {int(ibov_ref):,}".replace(",", ".")

def fmt_val(v):
    return f"{v:+.2f}M".replace(".", ",") if abs(v) >= 0.1 else f"{v*1000:+.0f}K"

def montar_anotacoes_fora(col_vol, col_oi, max_eixo):
    anotacoes = []
    for idx_y, (vv, vo) in enumerate(zip(grp[col_vol], grp[col_oi])):
        ponta = vv if abs(vv) >= abs(vo) else vo
        lado_pos = ponta >= 0
        texto = f"<b>{fmt_val(vv)} <span style='color:#CBD5E1;'>({fmt_val(vo)})</span></b>"
        offset_x = ponta + (max_eixo * 0.035) if lado_pos else ponta - (max_eixo * 0.035)
        anotacoes.append(dict(
            x=offset_x, y=idx_y, text=texto,
            xanchor="left" if lado_pos else "right",
            yanchor="middle", showarrow=False,
            font=dict(size=12, color="#FFFFFF")
        ))
    return anotacoes

max_d = max(grp["DEX_OI"].abs().max(), grp["DEX_Vol"].abs().max(), 0.5) * 2.45
max_g = max(grp["GEX_OI"].abs().max(), grp["GEX_Vol"].abs().max(), 0.1) * 2.45
max_v = max(grp["Vanna_OI"].abs().max(), grp["Vanna_Vol"].abs().max(), 0.05) * 2.50

layout_triplo = dict(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117",
    font=dict(color="#F8FAFC", size=12),
    barmode="overlay", showlegend=False, height=640,
    yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=11, color="#FFFFFF")),
    margin=dict(l=70, r=20, t=45, b=25)
)

col_d, col_g, col_v = st.columns(3)

with col_d:
    fig_d = go.Figure()
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_OI"], orientation="h", marker_color=["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 145, 0, 0.25)" for v in grp["DEX_OI"]]))
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_Vol"], orientation="h", marker_color=["#00E676" if v >= 0 else "#FF9100" for v in grp["DEX_Vol"]], width=0.45))
    fig_d.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_d.update_layout(title=dict(text="DELTA FLOW (DEX) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_d, max_d], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_fora("DEX_Vol", "DEX_OI", max_d), **layout_triplo)
    st.plotly_chart(fig_d, use_container_width=True)

with col_g:
    fig_g = go.Figure()
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_OI"], orientation="h", marker_color=["rgba(170, 0, 255, 0.28)" if v >= 0 else "rgba(255, 145, 0, 0.28)" for v in grp["GEX_OI"]]))
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_Vol"], orientation="h", marker_color=["#AA00FF" if v >= 0 else "#FF9100" for v in grp["GEX_Vol"]], width=0.45))
    fig_g.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_g.update_layout(title=dict(text="EXPOSICAO GAMA (GEX) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_g, max_g], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_fora("GEX_Vol", "GEX_OI", max_g), **layout_triplo)
    st.plotly_chart(fig_g, use_container_width=True)

with col_v:
    fig_v = go.Figure()
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_OI"], orientation="h", marker_color=["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 23, 68, 0.25)" for v in grp["Vanna_OI"]]))
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_Vol"], orientation="h", marker_color=["#00E676" if v >= 0 else "#FF1744" for v in grp["Vanna_Vol"]], width=0.45))
    fig_v.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_v.update_layout(title=dict(text="VANNA (dDelta/dVol) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_v, max_v], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_fora("Vanna_Vol", "Vanna_OI", max_v), **layout_triplo)
    st.plotly_chart(fig_v, use_container_width=True)

l_ib1, l_ib2, l_ib3 = st.columns(3)
with l_ib1:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #00E676; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#00E676;">▲ DELTA FLOW (DEX) — Direcao do Hedge</b><br>
    • <b>1º Numero (Branco) & Barra Clara:</b> <b>Fluxo de Hoje (Vol)</b>.<br>
    • <b>2º Numero (Parenteses) & Barra Escura:</b> <b>Acumulado (OI)</b>.<br>
    • <b>Verde (+ Direita):</b> Compra de indice/acoes. <b>Laranja (- Esquerda):</b> Venda.
    </div>""", unsafe_allow_html=True)
with l_ib2:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #AA00FF; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#D500F9;">● EXPOSICAO GAMA (GEX) — Volatilidade</b><br>
    • <b>Formato na ponta:</b> <b>Hoje (Acumulado)</b> fora das barras.<br>
    • <b>Roxo (+ Direita):</b> <i>Long Gamma</i> (dealers travam o mercado na faixa).<br>
    • <b>Laranja (- Esquerda):</b> <i>Short Gamma</i> (dealers aceleram rompimentos).
    </div>""", unsafe_allow_html=True)
with l_ib3:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #FFD600; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#FFD600;">⚡ VANNA — Efeito da Volatilidade (IV)</b><br>
    • <b>Formato na ponta:</b> <b>Hoje (Acumulado)</b> fora das barras.<br>
    • <b>Verde (+ Direita):</b> Queda da IV gera recompra de WIN (alta).<br>
    • <b>Vermelho (- Esquerda):</b> Alta da IV gera venda de WIN (queda).
    </div>""", unsafe_allow_html=True)
st.write("")
st.markdown("### 🏦 MATRIZ ACUMULADA POR NIVEL DO IBOV / WIN (±8% DO FECHAMENTO)")
st.caption("Soma e acumula OI, Volume, GEX e DEX de todas as blue chips e BOVA11 em cada regiao de pontuacao do indice.")

col_cfg1, col_cfg2 = st.columns(2)
with col_cfg1:
    converter_win = st.checkbox("Converter pontos do IBOV para Mini Indice (WIN / IND)?", value=True)
with col_cfg2:
    win_atual_input = st.number_input("Cotacao Atual WIN / IND (para calibrar tabela e Profit):", min_value=50000, max_value=300000, value=int(round(ibov_ref * 1.015)), step=50, key="num_win_duplo")

fator_win_tab = (win_atual_input / ibov_ref) if converter_win else 1.0

df_niv = df.copy()
df_niv["Strike_Exato_R$"] = (df_niv["Spot"] * (1 + df_niv["Faixa_Spot_%"] / 100.0)).round(2)
df_niv["Pontos_IBOV_Exato"] = ibov_ref * (df_niv["Strike_Exato_R$"] / df_niv["Spot"])
df_niv["Nivel_IBOV"] = (df_niv["Pontos_IBOV_Exato"] / 250.0).round(0).astype(int) * 250
df_niv = df_niv[df_niv["Nivel_IBOV"].between(ibov_ref * 0.92, ibov_ref * 1.08)]

linhas_acum = list()
for nivel_pts in sorted(df_niv["Nivel_IBOV"].unique(), reverse=True):
    sub_n = df_niv[df_niv["Nivel_IBOV"] == nivel_pts]
    sub_c = sub_n[sub_n["Tipo"] == "Call"]
    sub_p = sub_n[sub_n["Tipo"] == "Put"]

    oi_c, oi_p = int(sub_c["OI"].sum()), int(sub_p["OI"].sum())
    vol_c, vol_p = int(sub_c["Vol"].sum()), int(sub_p["Vol"].sum())
    net_g, net_d = float(sub_n["GEX_OI"].sum()), float(sub_n["DEX_OI"].sum())

    top_3_ativos = (
        sub_n.assign(Forca=sub_n["GEX_OI"].abs() + sub_n["DEX_OI"].abs())
        .groupby("Ativo")["Forca"].sum()
        .nlargest(3).index.tolist()
    )
    lideres_str = ", ".join(top_3_ativos)

    oi_tot = max(oi_c + oi_p, 1)
    vol_tot = vol_c + vol_p
    ratio_vo = vol_tot / oi_tot
    dist_pct = abs((nivel_pts / ibov_ref) - 1.0) * 100.0

    if ratio_vo > 0.95 and dist_pct <= 2.0 and vol_c > vol_p:
        status_n = "🟢 Abertura Call (Alta)"
    elif ratio_vo > 0.95 and dist_pct <= 2.0 and vol_p >= vol_c:
        status_n = "🔴 Abertura Put (Baixa)"
    elif ratio_vo <= 0.45:
        status_n = "🔵 Muro Passivo (Defesa)"
    else:
        status_n = "🟡 Realizacao / Giro"

    linhas_acum.append({
        "Nivel_IBOV": int(nivel_pts),
        "Nivel_WIN_Est": int(round(nivel_pts * fator_win_tab)),
        "Status_Fluxo": status_n,
        "OI_Call": oi_c, "OI_Put": oi_p, "Vol_Call": vol_c, "Vol_Put": vol_p,
        "Net_GEX": net_g, "Net_DEX": net_d, "Ativos_Dominantes": lideres_str
    })

df_tabela_acum = pd.DataFrame(linhas_acum)
if not df_tabela_acum.empty:
    df_tabela_acum["GEX_Acumulado"] = df_tabela_acum["Net_GEX"].cumsum()
    st.dataframe(
        df_tabela_acum[[
            "Nivel_IBOV", "Nivel_WIN_Est", "Status_Fluxo",
            "OI_Call", "OI_Put", "Vol_Call", "Vol_Put",
            "Net_GEX", "GEX_Acumulado", "Net_DEX", "Ativos_Dominantes"
        ]].style.format({
            "Nivel_IBOV": "{:,.0f} pts", "Nivel_WIN_Est": "{:,.0f} pts",
            "OI_Call": "{:,.0f}", "OI_Put": "{:,.0f}",
            "Vol_Call": "{:,.0f}", "Vol_Put": "{:,.0f}",
            "Net_GEX": "R$ {:+.2f} M", "GEX_Acumulado": "R$ {:+.2f} M",
            "Net_DEX": "R$ {:+.2f} M"
        }),
        use_container_width=True, hide_index=True, height=460
    )

st.markdown(f"""
<div style="background-color:#11161D; border:1px solid #232A34; border-radius:8px; padding:14px 18px; margin-top:10px; font-size:0.84rem; line-height:1.55;">
<b style="color:#00E5FF; font-size:0.95rem;">📖 O QUE ACONTECE QUANDO O IBOV / WIN CHEGA EM CADA REGIAO DA TABELA ACIMA:</b><br><br>
<table style="width:100%; border-collapse:collapse; color:#E2E8F0;">
  <tr style="border-bottom:1px solid #232A34; text-align:left; color:#8B949E;">
    <th style="padding:7px; width:24%;">Regiao / Status na Tabela</th>
    <th style="padding:7px; width:40%;">O que Acontece nos Bastidores (Institucionais)</th>
    <th style="padding:7px; width:36%;">Possivel Acao ao Tocar o Nivel</th>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🔵 Muro Passivo (Defesa)</b><br><span style="color:#58A6FF; font-size:0.78rem;">OI muito alto + Volume baixo</span></td>
    <td style="padding:7px;">Grande estoque de opcoes antigas sem giro novo. Os <i>Market Makers</i> defendem a faixa vendendo na resistencia e comprando no suporte.</td>
    <td style="padding:7px;"><b>Rejeicao / Volta ao Meio:</b> Alta chance de segurar o preco e devolver o movimento. Excelente ponto para <b>operacoes de reversao</b>.</td>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🟢 Abertura Call (Alta)</b><br><span style="color:#3FB950; font-size:0.78rem;">Volume novo forte na compra</span></td>
    <td style="padding:7px;">Players entrando agora apostando na alta. Os bancos precisam comprar WIN/acoes para cobrir o risco (<i>Delta Hedge</i>).</td>
    <td style="padding:7px;"><b>Rompimento e Impulso:</b> Se superar o nivel com candle forte, tende a acelerar rumo ao <b>Call Wall ({cw_pts:,} pts)</b>. Evite vender contra.</td>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🔴 Abertura Put (Baixa)</b><br><span style="color:#F85149; font-size:0.78rem;">Volume novo forte na venda</span></td>
    <td style="padding:7px;">Fundos montando protecao ou aposta na queda. Os dealers vendem indice futuro para equilibrar o livro, empurrando o WIN para baixo.</td>
    <td style="padding:7px;"><b>Aceleracao Vendedora:</b> Perder o suporte com fluxo vendedor abre espaco rapido ate o <b>Put Wall ({pw_pts:,} pts)</b>.</td>
  </tr>
  <tr>
    <td style="padding:7px;"><b>🟡 Realizacao / Giro</b><br><span style="color:#FFD600; font-size:0.78rem;">Niveis extremos (&gt; 2% do Spot)</span></td>
    <td style="padding:7px;">Quem comprou opcoes antes esta encerrando no alvo para embolsar lucro, fazendo os bancos desmontarem o hedge contrario.</td>
    <td style="padding:7px;"><b>Exaustao no Alvo:</b> Ponto ideal para <b>realizar parciais ou zerar trades a favor da tendencia</b> e aguardar confirmacao.</td>
  </tr>
</table>
</div>
""".replace(",", "."), unsafe_allow_html=True)
st.write("")
st.markdown("### 📟 GERADORES PROFIT PRO — IBOV À VISTA + MINI INDICE WIN (±8% DO FECHAMENTO)")
st.caption("Cada gerador traz toda a grade de ±8% ja com o parametro 'Abertura_Pregao(0)' editavel direto no grafico do Profit.")

regime_str = "LONG GAMMA (REJEICAO)" if net_gex >= 0 else "SHORT GAMMA (ACELERACAO)"

df_tmp = df_raw[df_raw["Ativo"].isin(ativos)].copy()
df_tmp["Strike_R$"] = (df_tmp["Spot"] * (1 + df_tmp["Faixa_Spot_%"] / 100.0)).round(2)
df_tmp["Nivel_Real"] = (ibov_ref * (df_tmp["Strike_R$"] / df_tmp["Spot"])).round(0).astype(int)
df_tmp = df_tmp[df_tmp["Nivel_Real"].between(ibov_ref * 0.92, ibov_ref * 1.08)]
df_tmp["Vol_Positivo"] = np.where(df_tmp["Tipo"] == "Call", df_tmp["Vol"], 0)
df_tmp["Vol_Negativo"] = np.where(df_tmp["Tipo"] == "Put", -df_tmp["Vol"], 0)

df_export = df_tmp.groupby("Nivel_Real").agg(
    DEX_OI=("DEX_OI", "sum"), GEX_OI=("GEX_OI", "sum"),
    Vol_Pos=("Vol_Positivo", "sum"), Vol_Neg=("Vol_Negativo", "sum")
).reset_index().sort_values("Nivel_Real")

df_export["Forca_Total"] = df_export["GEX_OI"].abs() * 10 + df_export["DEX_OI"].abs() + (df_export["Vol_Pos"] + df_export["Vol_Neg"].abs()) / 100000.0

def filtrar_sem_sobreposicao(df_sub, min_dist=350):
    selecionados = list()
    ultimo_nivel = None
    for _, row in df_sub.iterrows():
        nv = int(row["Nivel_Real"])
        if ultimo_nivel is None or abs(nv - ultimo_nivel) >= min_dist:
            selecionados.append(row)
            ultimo_nivel = nv
    return pd.DataFrame(selecionados)

spot_int = int(round(ibov_ref))
acima_all = filtrar_sem_sobreposicao(df_export[df_export["Nivel_Real"] > spot_int].sort_values(["Nivel_Real", "Forca_Total"], ascending=[True, False]), min_dist=350)
abaixo_all = filtrar_sem_sobreposicao(df_export[df_export["Nivel_Real"] < spot_int].sort_values(["Nivel_Real", "Forca_Total"], ascending=[False, False]), min_dist=350)
grade_8_niveis = pd.concat([acima_all, abaixo_all]).sort_values("Nivel_Real", ascending=False)
max_forca = max(grade_8_niveis["Forca_Total"].max(), 0.001) if not grade_8_niveis.empty else 1.0

def montar_codigo_ntsl(fator_mult, tag_ativo, modo_simplificado=False):
    p_spot = int(round(ibov_ref * fator_mult))
    linhas_str = ""
    for _, row_p in grade_8_niveis.iterrows():
        nivel_pt = int(round(row_p["Nivel_Real"] * fator_mult))
        gex_v = float(row_p["GEX_OI"])
        dex_v = float(row_p["DEX_OI"])
        vp_k = int(round(row_p["Vol_Pos"] / 1000.0))
        vn_k = int(round(abs(row_p["Vol_Neg"]) / 1000.0))

        espessura = int(np.clip(round((row_p["Forca_Total"] / max_forca) * 4), 1, 4))
        estilo = 0 if espessura >= 3 else 1
        gex_fmt = formatar_valor_fin(gex_v)
        dex_fmt = formatar_valor_fin(dex_v)

        if modo_simplificado:
            if abs(nivel_pt - int(round(cw_pts * fator_mult))) <= 200:
                tag, cor_ntsl = "TETO FORTE (Rejeicao)", "clLime"
            elif abs(nivel_pt - int(round(pw_pts * fator_mult))) <= 200:
                tag, cor_ntsl = "PISO FORTE (Suporte)", "clRed"
            elif abs(nivel_pt - int(round(gf_pts * fator_mult))) <= 200:
                tag, cor_ntsl = "PONTO DE VIRADA", "clAqua"
            elif gex_v >= 0:
                tag, cor_ntsl = "FREIO (Travado)", "clFuchsia"
            else:
                tag, cor_ntsl = "ACELERADOR (Volatil)", "clYellow"
            direcao = "COMPRA" if dex_v >= 0 else "VENDA"
            rotulo = f"{tag} | Forca: {gex_fmt} | Pressao: {direcao} | {vp_k}k Compra x {vn_k}k Venda"
        else:
            if abs(nivel_pt - int(round(cw_pts * fator_mult))) <= 200:
                tag, cor_ntsl = "CALL WALL", "clLime"
            elif abs(nivel_pt - int(round(pw_pts * fator_mult))) <= 200:
                tag, cor_ntsl = "PUT WALL", "clRed"
            elif abs(nivel_pt - int(round(gf_pts * fator_mult))) <= 200:
                tag, cor_ntsl = "GAMMA FLIP", "clAqua"
            elif gex_v >= 0:
                tag, cor_ntsl = "LONG GEX (+)", "clFuchsia"
            else:
                tag, cor_ntsl = "SHORT GEX (-)", "clYellow"
            rotulo = f"{tag} | GEX: {gex_fmt} | DEX: {dex_fmt} | Vol: +{vp_k}k / -{vn_k}k"

        linhas_str += f'    HorizontalLineCustom(Round(({nivel_pt}.0 * Fator) / 5) * 5, {cor_ntsl}, {espessura}, {estilo}, "{rotulo}", 8, tpTopRight, 0, 0, 0, 900, 1900);\n'

    return f"""// =========================================================================
// TERMINAL GAMMA {tag_ativo} - GRADE ±8% + CALIBRACAO ABERTURA (PROFIT PRO)
// Regime: {regime_str} | GEX Liq Total: R$ {net_gex:,.1f}M
// =========================================================================
input
  Abertura_Pregao(0); // Digite a abertura as 08:58 ou deixe 0 para manter base

var
  linesDrawn : boolean;
  Fator, SpotPlot : float;

begin
  if (Abertura_Pregao > 0) then
    Fator := Abertura_Pregao / {p_spot}.0
  else
    Fator := 1.0;

  SpotPlot := Round(({p_spot}.0 * Fator) / 5) * 5;
  Plot(SpotPlot);
  SetPlotColor(1, clAqua);
  SetPlotWidth(1, 2);

  if (not linesDrawn) then
  begin
{linhas_str}    linesDrawn := true;
  end;
end;"""

codigo_ibov_ntsl = montar_codigo_ntsl(1.0, "IBOV", modo_simplificado=False)
codigo_win_ntsl = montar_codigo_ntsl(win_atual_input / ibov_ref, "WIN", modo_simplificado=True)

col_gen1, col_gen2 = st.columns(2)
with col_gen1:
    st.markdown("#### 🇧🇷 1. Indicador IBOV ±8% (À Vista)")
    st.download_button("📥 Baixar Indicador IBOV ±8% (.txt)", codigo_ibov_ntsl, "Indicador_IBOV_8pct_Profit.txt", "text/plain", key="dl_ibov")
    st.code(codigo_ibov_ntsl, language="text")

with col_gen2:
    st.markdown("#### ⚡ 2. Indicador WIN ±8% (Mini Índice Futuro)")
    st.download_button("📥 Baixar Indicador WIN ±8% (.txt)", codigo_win_ntsl, "Indicador_WIN_8pct_Profit.txt", "text/plain", key="dl_win")
    st.code(codigo_win_ntsl, language="text")
