import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

CSV = Path(__file__).parent / "data" / "signals.csv"
AMBER, GREEN, RED, MUTED = "#ff9900", "#00d47e", "#ff3b3b", "#7d828c"
SCALE = [[0, GREEN], [0.5, AMBER], [1, RED]]

st.set_page_config(page_title="Bluff Detector", layout="wide")
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap');
.stApp, .stApp div, .stApp p, .stApp label, .stApp input {{font-family:'JetBrains Mono','Roboto Mono',monospace}}
.stApp {{background:#0a0a0c}}
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"] {{display:none}}
.block-container {{padding:.6rem 1rem;max-width:100%}}
h3 {{color:{AMBER};font-size:.95rem!important;padding:0!important}}
.bar {{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;border:1px solid #1a1d24;
  border-bottom:2px solid {AMBER};padding:8px 12px;font-size:.8rem}}
.kpis {{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:8px}}
@media (max-width:800px) {{.kpis {{grid-template-columns:repeat(2,1fr)}}}}
.kpi {{border:1px solid #1a1d24;background:#0f1014;padding:10px 12px;color:{MUTED};font-size:.7rem}}
.kpi b {{display:block;font-size:1.6rem}}
.quote {{border-left:3px solid {AMBER};background:#0f1014;padding:12px;font-size:.82rem;line-height:1.6}}
.track {{background:#1a1d24;height:10px;margin:4px 0 12px}}
</style>""", unsafe_allow_html=True)

@st.cache_data(ttl=900)
def load(mtime):  # mtime busts the cache when the file changes
    return pd.read_csv(CSV)

def color(v, amber=40, red=70):
    return RED if v > red else AMBER if v >= amber else GREEN

def style(fig, height):
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=20, r=20, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="JetBrains Mono, monospace", size=11))
    fig.update_xaxes(gridcolor="#16181e", zerolinecolor="#2a2e38")
    fig.update_yaxes(gridcolor="#16181e", zerolinecolor="#2a2e38")
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})

if not CSV.exists():
    st.warning("No data yet. Run the “Update signals” workflow in GitHub Actions, "
               "or `python fetch_and_score.py` locally.")
    st.stop()

df = load(CSV.stat().st_mtime).sort_values("posterior_downside", ascending=False).reset_index(drop=True)
zscore = lambda s: (s - s.mean()) / (s.std(ddof=0) or 1)
df["divergence"] = zscore(df.hedging_score) + zscore(df.return_pct)

# Header and KPI strip
updated = df.updated_utc.max()
high = int((df.posterior_downside > 70).sum())
stale = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(updated, utc=True)).days >= 4
status, tone = (("DATA STALE", AMBER) if stale else ("RISK ALERT", RED) if high >= 3
                else ("CAUTION", AMBER) if high else ("NOMINAL", GREEN))
st.markdown(f"""<div class="bar"><b style="color:{AMBER}">EARNINGS BLUFF DETECTOR</b>
<span>Updated {updated} UTC</span><span>Universe: {len(df)} active</span>
<span style="color:{tone}">Signal: {status}</span></div>""", unsafe_allow_html=True)

top, div = df.iloc[0], df.loc[df.divergence.idxmax()]
kpis = [("TOP FLAGGED TICKER", top.ticker, f"{top.posterior_downside:.1f}% downside risk", color(top.posterior_downside)),
        ("AVG HEDGING INDEX", f"{df.hedging_score.mean():.1f}", "0 assertive, 100 evasive", AMBER),
        ("HIGH-RISK SIGNALS (>70%)", high, f"of {len(df)} names", RED if high else GREEN),
        ("MAX DIVERGENCE", div.ticker, f"hedge {div.hedging_score:.0f}, return {div.return_pct:+.1f}%", AMBER)]
st.markdown('<div class="kpis">' + "".join(
    f'<div class="kpi">{k}<b style="color:{c}">{v}</b>{s}</div>' for k, v, s, c in kpis) + "</div>",
    unsafe_allow_html=True)

left, right = st.columns([3, 2])
with left.container(border=True):
    st.subheader("A. Divergence radar")
    fig = go.Figure(go.Scatter(
        x=df.hedging_score, y=df.return_pct, text=df.ticker, mode="markers+text", textposition="top center",
        marker=dict(size=df.vol_30d_pct, sizemode="area", sizeref=2 * df.vol_30d_pct.max() / 34 ** 2,
                    sizemin=6, color=df.posterior_downside, cmin=0, cmax=100, colorscale=SCALE,
                    colorbar=dict(title="Risk %", thickness=8)),
        customdata=df[["sector", "vol_30d_pct", "sentiment", "posterior_downside"]],
        hovertemplate="<b>%{text}</b> %{customdata[0]}<br>Hedging %{x:.1f}<br>Return %{y:+.2f}%"
                      "<br>30d vol %{customdata[1]:.1f}%<br>Sentiment %{customdata[2]:+.2f}"
                      "<br>Downside risk %{customdata[3]:.1f}%<extra></extra>"))
    x0, x1, xm = df.hedging_score.min() - 5, df.hedging_score.max() + 5, df.hedging_score.mean()
    y = max(df.return_pct.abs().max() * 1.3, 5)
    fig.add_shape(type="rect", x0=xm, x1=x1, y0=0, y1=y, fillcolor=RED, opacity=0.07, line_width=0)
    fig.add_vline(x=xm, line=dict(color=MUTED, dash="dot", width=1))
    fig.add_hline(y=0, line=dict(color=MUTED, dash="dot", width=1))
    for x, yy, label, c in [(x1, y, "BLUFF / OVEREXTENDED", RED), (x0, y, "CONFIDENT RALLY", GREEN),
                            (x1, -y, "CAUTIOUS SELL-OFF", AMBER), (x0, -y, "CONFIDENT DIP", MUTED)]:
        fig.add_annotation(x=x, y=yy, text=label, showarrow=False, font=dict(color=c, size=10),
                           xanchor="right" if x == x1 else "left", yanchor="top" if yy > 0 else "bottom")
    fig.update_xaxes(title="Hedging score", range=[x0, x1])
    fig.update_yaxes(title="1-month return (%)", range=[-y, y])
    style(fig, 430)

with right.container(border=True):
    st.subheader("B. Live risk matrix")
    names = {"ticker": "Ticker", "posterior_downside": "Risk %", "hedging_score": "Hedge",
             "return_pct": "Ret %", "vol_30d_pct": "Vol %", "sentiment": "Sent", "prior_risk": "Prior %"}
    cell = lambda c: f"color:{c};background-color:{c}26"
    hm, hs = df.hedging_score.mean(), df.hedging_score.std(ddof=0)
    table = (df[list(names)].rename(columns=names).style
             .map(lambda v: cell(color(v)), subset=["Risk %", "Prior %"])
             .map(lambda v: cell(color(v, hm, hm + hs)), subset=["Hedge"])
             .map(lambda v: cell(RED if v <= 0 else AMBER if v < 0.2 else GREEN), subset=["Sent"])
             .format("{:.1f}", subset=["Risk %", "Hedge", "Vol %", "Prior %"])
             .format("{:+.2f}", subset=["Ret %", "Sent"]))
    st.dataframe(table, hide_index=True, height=430)

with st.container(border=True):
    st.subheader("C. Single-stock drilldown")
    pick = st.selectbox("Ticker", df.ticker)
    r = df[df.ticker == pick].iloc[0]
    g, b, q = st.columns([1, 1, 1.3])
    with g:
        steps = [dict(range=rg, color=c) for rg, c in (([0, 40], "rgba(0,212,126,.15)"),
                 ([40, 70], "rgba(255,153,0,.15)"), ([70, 100], "rgba(255,59,59,.2)"))]
        style(go.Figure(go.Indicator(
            mode="gauge+number", value=r.posterior_downside, number=dict(suffix="%"),
            title=dict(text="Bayesian downside risk"),
            gauge=dict(axis=dict(range=[0, 100]), steps=steps,
                       bar=dict(color=color(r.posterior_downside))))), 260)
    with b:
        fig = go.Figure(go.Bar(orientation="h", y=["Universe avg", pick],
                               x=[df.hedging_score.mean(), r.hedging_score],
                               marker_color=[MUTED, AMBER], texttemplate="%{x:.1f}"))
        fig.update_xaxes(title="Hedging score")
        style(fig, 160)
        for label, v in (("Prior (price only)", r.prior_risk), ("Posterior (with language)", r.posterior_downside)):
            st.markdown(f'{label}: <b>{v:.1f}%</b><div class="track"><div style="width:{v}%;height:10px;'
                        f'background:{color(v)}"></div></div>', unsafe_allow_html=True)
    with q:
        snippet = html.escape(str(r.snippet)).replace("$", "&#36;")
        st.markdown(f'<div class="quote">{snippet}</div>', unsafe_allow_html=True)
        st.markdown(f"[Open the 8-K exhibit filed {r.filing_date}]({r.filing_url})")
