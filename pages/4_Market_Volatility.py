"""
Market Volatility — how big a move to expect tomorrow, and how often the "impossible" ones happen.

All the statistics come from my quant-toolkit package
(https://github.com/vickywang0329/quant-toolkit), so this page only loads
prices and draws. The volatility for each day is an EWMA forecast built from
earlier days only, never from the day itself.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import i18n
from decision_engine import db
from watchlist import WATCHLIST
from quant_toolkit import distribution, returns, volatility

BENCHMARK = db.COLUMNS["benchmark_stock_id"]
HISTORY_DAYS = 3000          # load everything the database has; it's one or a few stocks
MIN_RETURNS = 120            # EWMA needs 60 days to warm up, plus enough days to say anything
PRICE_LIMIT = 0.105          # simple daily move beyond the 10% limit (plus tick rounding) = data problem
# Regime cut-offs on sigma / long-run sigma. These are my starting assumptions, not backtested.
CALM, ELEVATED, EXTREME = 0.75, 1.5, 2.5

TEXT = {
    "page_title": {"zh": "市場波動", "en": "Market Volatility"},
    "title": {"zh": "市場波動：明天大概會動多少", "en": "Market Volatility: how much tomorrow might move"},
    "data_updated": {"zh": "資料更新至 {date}，使用 {start} 起共 {n} 個交易日",
                     "en": "Data as of {date}, using {n} trading days since {start}"},
    "pick_stock": {"zh": "標的", "en": "Ticker"},
    "no_data": {"zh": "資料不足，至少需要 {n} 個交易日的價格。", "en": "Not enough data: need at least {n} trading days of prices."},
    "data_warning": {"zh": "以下日期的單日漲跌超過 ±10.5%，超出台股漲跌幅限制，可能是資料問題（例如未還原的分割）：{dates}",
                     "en": "These days moved more than ±10.5%, beyond Taiwan's daily price limit — likely a data problem (e.g. an unadjusted split): {dates}"},

    "m_sigma": {"zh": "明日預估日波動 σ", "en": "Next-day volatility σ"},
    "m_sigma_delta": {"zh": "平均的 {x:.1f} 倍", "en": "{x:.1f}× the average"},
    "m_close": {"zh": "{sid} 最新收盤價（元）", "en": "{sid} latest close (TWD)"},
    "m_range1": {"zh": "明日 ±1σ 區間（約 68%，元）", "en": "Next-day ±1σ range (~68%, TWD)"},
    "m_range2": {"zh": "明日 ±2σ 區間（約 95%，元）", "en": "Next-day ±2σ range (~95%, TWD)"},
    "m_regime": {"zh": "波動狀態", "en": "Volatility regime"},
    "regime_calm": {"zh": "平靜", "en": "Calm"},
    "regime_normal": {"zh": "正常", "en": "Normal"},
    "regime_elevated": {"zh": "偏高", "en": "Elevated"},
    "regime_extreme": {"zh": "極高", "en": "Extreme"},
    "regime_help": {"zh": "σ 除以資料期間的平均日波動：<0.75 平靜、0.75–1.5 正常、1.5–2.5 偏高、>2.5 極高（門檻為初始假設，尚未回測）",
                    "en": "σ divided by the average daily volatility over the data: <0.75 calm, 0.75–1.5 normal, 1.5–2.5 elevated, >2.5 extreme (starting assumptions, not backtested)"},

    "chart_title": {"zh": "每日的條件波動（EWMA）", "en": "Daily conditional volatility (EWMA)"},
    "chart_sigma": {"zh": "EWMA 日波動", "en": "EWMA daily σ"},
    "chart_avg": {"zh": "資料期間平均", "en": "Average over the data"},
    "chart_events": {"zh": "超過 4σ 的日子（以平均波動衡量）", "en": "Days beyond 4σ (measured with the average σ)"},
    "chart_y": {"zh": "日波動（%）", "en": "Daily σ (%)"},

    "down_title": {"zh": "明天下跌超過 1、2、3 個 σ 的機率", "en": "Chance tomorrow falls more than 1, 2 or 3 σ"},
    "col_k": {"zh": "下跌幅度", "en": "Drop"},
    "col_level": {"zh": "{sid} 收盤價會到（元）", "en": "{sid} close would be (TWD)"},
    "col_normal": {"zh": "常態分配", "en": "Normal"},
    "col_t": {"zh": "t 分配", "en": "Student t"},
    "col_hist": {"zh": "歷史經驗", "en": "Historical"},
    "down_note": {"zh": "「歷史經驗」＝把過去每天的報酬除以當天的 EWMA σ，看有多少比例跌超過 k 個 σ（過濾歷史模擬法）。越往尾巴，常態分配低估得越多。",
                  "en": "\"Historical\" = each past day's return divided by that day's EWMA σ, then the share that fell more than k σ (filtered historical simulation). The further into the tail, the more the normal model underestimates."},

    "decay_title": {"zh": "如果接下來都是普通的日子，波動多久會退燒", "en": "If the coming days are ordinary, how fast the volatility estimate cools down"},
    "decay_days": {"zh": "{d} 天後", "en": "In {d} days"},
    "decay_note": {"zh": "EWMA 對一次衝擊的記憶大約 {h:.0f} 天減半，所以高波動不會一下子消失。",
                   "en": "An EWMA shock loses half its weight in about {h:.0f} days, so high volatility doesn't vanish overnight."},

    "tail_title": {"zh": "厚尾檢查（資料期間內）", "en": "Fat-tail check (over the data)"},
    "tail_kurt": {"zh": "超額峰態（常態 = 0）", "en": "Excess kurtosis (normal = 0)"},
    "tail_events": {"zh": "超過 4σ 的天數：實際 / 常態預測", "en": "Days beyond 4σ: observed / normal expects"},
    "tail_cond": {"zh": "改用當天 EWMA σ 衡量後的 4σ 天數", "en": "4σ days when measured with that day's EWMA σ"},

    "how_title": {"zh": "這些數字怎麼算的？", "en": "How are these numbers calculated?"},
    "how_body": {
        "zh": """
- **報酬**：每日對數報酬 ln(今天收盤 ÷ 昨天收盤)。價格已還原股票分割，但**未還原股息**，除息日會多出一點下跌。
- **EWMA 波動**：今天的變異數 = 0.94 × 昨天的變異數 + 0.06 × 昨天報酬的平方（RiskMetrics）。每一天的 σ 只用到前一天為止的資料，不會偷看當天。
- **±kσ 區間**：明天收盤落在 收盤價 × e^(±k × σ) 之間；常態下 ±1σ 約 68%、±2σ 約 95%，真實市場尾巴更厚。
- **下跌機率**：三種算法並列。t 分配是擬合在「報酬 ÷ 當天 σ」上；歷史經驗直接數過去的比例。
- **限制**：資料期間越短，平均波動與尾部機率越不穩定；台股漲跌幅 10% 的限制也會截斷極端值。

計算程式：[quant-toolkit](https://github.com/vickywang0329/quant-toolkit)（附單元測試）。這是風險參考，不是買賣建議。
""",
        "en": """
- **Returns**: daily log returns ln(close today ÷ close yesterday). Prices are split-adjusted but **not dividend-adjusted**, so ex-dividend days show a slightly larger drop.
- **EWMA volatility**: today's variance = 0.94 × yesterday's variance + 0.06 × yesterday's squared return (RiskMetrics). Each day's σ only uses data up to the day before.
- **±kσ range**: tomorrow's close within close × e^(±k × σ); under a normal model ±1σ covers about 68% and ±2σ about 95%, real markets have fatter tails.
- **Downside probabilities**: three methods side by side. The t is fitted to "return ÷ that day's σ"; historical simply counts past days.
- **Limits**: the shorter the data, the noisier the average volatility and tail estimates; Taiwan's 10% daily price limit also clips the extremes.

Code: [quant-toolkit](https://github.com/vickywang0329/quant-toolkit) (with unit tests). This is a risk reference, not trading advice.
""",
    },
}


def t(key: str, **kwargs) -> str:
    template = TEXT[key][i18n.get_lang()]
    return template.format(**kwargs) if kwargs else template


@st.cache_data(ttl=3600)
def load_closes(stock_id: str) -> pd.Series:
    df = db.load_price_history([stock_id], lookback_days=HISTORY_DAYS)
    if df.empty:
        return pd.Series(dtype=float)
    s = df.set_index(pd.to_datetime(df["date"]))["close"].astype(float)
    return s[~s.index.duplicated(keep="last")].sort_index()


def price_fmt(x: float) -> str:
    # Stock prices need cents (0050 near 100), index-sized numbers don't.
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.2f}"


def regime_label(ratio: float) -> str:
    if ratio < CALM:
        return t("regime_calm")
    if ratio < ELEVATED:
        return t("regime_normal")
    if ratio < EXTREME:
        return t("regime_elevated")
    return t("regime_extreme")


st.set_page_config(page_title=t("page_title"), layout="wide")
i18n.init_language()
st.title(t("title"))

options = [BENCHMARK] + [s for s in WATCHLIST if s != BENCHMARK]
stock_id = st.sidebar.selectbox(t("pick_stock"), options=options, index=0)

closes = load_closes(stock_id)
r = returns.log_returns(closes) if len(closes) > 1 else pd.Series(dtype=float)
if len(r) < MIN_RETURNS:
    st.warning(t("no_data", n=MIN_RETURNS))
    st.stop()

st.caption(t("data_updated", date=closes.index[-1].strftime("%Y/%m/%d"),
             start=closes.index[0].strftime("%Y/%m/%d"), n=len(closes)))

# I'd rather show a loud warning than quietly fold a bad price into every number below.
# Compare the simple % move, not the log return: a real 10% limit-down is ln(0.9) = -10.54% in log terms.
bad = r[np.expm1(r).abs() > PRICE_LIMIT]
if not bad.empty:
    st.error(t("data_warning", dates=", ".join(d.strftime("%Y/%m/%d") for d in bad.index)))

ew = volatility.ewma_variance(r)
sigma = ew.attrs["next_sigma"]
avg_sigma = float(r.std(ddof=1))
ratio = sigma / avg_sigma
last = float(closes.iloc[-1])
ranges = volatility.move_ranges(last, sigma)

c0, c1, c2, c3, c4 = st.columns([1, 1, 1.5, 1.5, 1])
c0.metric(t("m_close", sid=stock_id), price_fmt(last))
c1.metric(t("m_sigma"), f"{sigma:.2%}", t("m_sigma_delta", x=ratio), delta_color="off")
c2.metric(t("m_range1"), f"{price_fmt(ranges.loc[1, 'down'])} – {price_fmt(ranges.loc[1, 'up'])}")
c3.metric(t("m_range2"), f"{price_fmt(ranges.loc[2, 'down'])} – {price_fmt(ranges.loc[2, 'up'])}")
c4.metric(t("m_regime"), regime_label(ratio), help=t("regime_help"))

# --- volatility over time, with the days a constant-σ view would call 4-sigma events ---
z_unc = (r - r.mean()) / avg_sigma
events = ew.index[(z_unc.loc[ew.index].abs() > 4)]
fig = go.Figure()
fig.add_trace(go.Scatter(x=ew.index, y=ew["sigma"] * 100, name=t("chart_sigma"), line=dict(width=1.6, color="#534AB7")))
fig.add_hline(y=avg_sigma * 100, line=dict(color="#C8382E", dash="dash"), annotation_text=t("chart_avg"))
if len(events):
    fig.add_trace(go.Scatter(x=events, y=ew.loc[events, "sigma"] * 100, mode="markers", name=t("chart_events"),
                             marker=dict(size=9, color="#D85A30")))
fig.update_layout(title=t("chart_title"), yaxis_title=t("chart_y"), height=380, margin=dict(l=10, r=10, t=50, b=10),
                  legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, width="stretch")

left, right = st.columns([3, 2])
with left:
    st.subheader(t("down_title"))
    probs = volatility.downside_probabilities(sigma, ew["z"])
    table = pd.DataFrame({
        t("col_k"): [f"-{k}σ  ({probs.loc[k, 'move']:.1%})" for k in probs.index],
        t("col_level", sid=stock_id): [price_fmt(last * np.exp(-k * sigma)) for k in probs.index],
        t("col_normal"): [f"{p:.2%}" for p in probs["normal"]],
        t("col_t"): [f"{p:.2%}" for p in probs["student_t"]],
        t("col_hist"): [f"{p:.2%}" for p in probs["historical"]],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(t("down_note"))

with right:
    st.subheader(t("decay_title"))
    path = volatility.decay_path(sigma, avg_sigma)
    st.dataframe(pd.DataFrame({
        "": [t("decay_days", d=d) for d in path.index],
        "σ": [f"{v:.2%}" for v in path.values],
    }), hide_index=True, width="stretch")
    st.caption(t("decay_note", h=volatility.half_life()))

st.subheader(t("tail_title"))
m = distribution.moments(r)
ev = distribution.sigma_event_table(r, ks=(4,))
k1, k2, k3 = st.columns(3)
k1.metric(t("tail_kurt"), f"{m.excess_kurtosis:.2f}")
k2.metric(t("tail_events"), f"{int(ev.loc[4, 'observed'])} / {ev.loc[4, 'expected_normal']:.2f}")
k3.metric(t("tail_cond"), f"{int((ew['z'].abs() > 4).sum())}")

with st.expander(t("how_title")):
    st.markdown(t("how_body"))
