import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from prophet import Prophet
from io import BytesIO
import warnings
warnings.filterwarnings("ignore")

# ── 頁面設定 ──────────────────────────────────────────────
st.set_page_config(page_title="訂單需求預測平台", page_icon="📦", layout="wide")

st.markdown("""
<style>
    .metric-card {
        background: white;
        border-left: 5px solid #2E7D32;
        padding: 16px 20px;
        border-radius: 6px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        margin-bottom: 8px;
    }
    .metric-card.red  { border-left-color: #C62828; }
    .metric-card.blue { border-left-color: #1565C0; }
    .metric-card.orange { border-left-color: #E65100; }
    .metric-label { font-size: 13px; color: #757575; margin-bottom: 4px; }
    .metric-value { font-size: 26px; font-weight: bold; color: #1A1A1A; }
    .metric-sub   { font-size: 12px; color: #9E9E9E; margin-top: 2px; }
    .section-title {
        font-size: 18px; font-weight: bold;
        color: #2E7D32; margin: 24px 0 12px 0;
        border-bottom: 2px solid #C8E6C9; padding-bottom: 6px;
    }
    .tip-box  { background:#E8F5E9; border-left:4px solid #43A047; padding:10px 16px; border-radius:4px; font-size:14px; color:#1B5E20; margin:8px 0; }
    .warn-box { background:#FFF8E1; border-left:4px solid #F9A825; padding:10px 16px; border-radius:4px; font-size:14px; color:#5D4037; margin:8px 0; }
    .good-box { background:#E8F5E9; border-left:4px solid #2E7D32; padding:10px 16px; border-radius:4px; font-size:15px; color:#1B5E20; margin:8px 0; }
    .bad-box  { background:#FFEBEE; border-left:4px solid #C62828; padding:10px 16px; border-radius:4px; font-size:15px; color:#B71C1C; margin:8px 0; }
</style>
""", unsafe_allow_html=True)

st.title("📦 訂單需求預測平台")
st.caption("上傳出貨記錄 → 自動分析趨勢 → 預測未來需求 | 東福塑膠 × NPUST 工管系")
st.markdown("---")

# ── 側邊欄 ────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 預測設定")

    forecast_months = st.slider("預測月數", 1, 12, 3, 1)

    unit_label = st.selectbox("數量單位", ["M（公尺）", "PCS（個）", "KG（公斤）", "自訂"])
    unit_label = st.text_input("單位名稱", value=unit_label.split("（")[0]) if unit_label == "自訂" else unit_label.split("（")[0]

    st.markdown("---")
    st.subheader("🎛️ 模型參數調整")

    changepoint_scale = st.slider(
        "趨勢彈性",
        min_value=0.01, max_value=0.5, value=0.3, step=0.01,
        help="數值越大，模型越跟著近期資料走；越小，趨勢越平滑穩定"
    )
    st.caption("← 穩定　　　　　靈敏 →")

    seasonality_scale = st.slider(
        "季節性強度",
        min_value=1.0, max_value=30.0, value=10.0, step=1.0,
        help="數值越大，模型越強調季節性波動（如農曆年、旺季）"
    )
    st.caption("← 淡化季節　　強調季節 →")

    test_months = st.slider(
        "驗證集月數（最後幾個月拿來測試）",
        min_value=2, max_value=6, value=3, step=1,
        help="模型只用這幾個月之前的資料訓練，預測這幾個月，再跟真實值比較"
    )

    st.markdown("---")
    st.markdown("""
    **📋 資料格式要求**
    - 需有「日期」欄位
    - 需有「數量」欄位（M 或 PCS）
    - 建議至少 15 個月歷史資料
    """)

# ── 上傳 ──────────────────────────────────────────────────
st.markdown("<div class='section-title'>① 上傳出貨資料</div>", unsafe_allow_html=True)
uploaded = st.file_uploader("選擇 Excel 檔案（.xlsx）", type=["xlsx"])

# ── 函數區 ────────────────────────────────────────────────
def load_and_aggregate(file):
    xl = pd.ExcelFile(file)
    df = pd.read_excel(xl, sheet_name=xl.sheet_names[0])
    date_col = qty_col = None
    for c in df.columns:
        if "日期" in str(c) or "date" in str(c).lower(): date_col = c
        if str(c) == "M" or str(c) == "數量" or "PCS" in str(c).upper(): qty_col = c
    if not date_col or not qty_col:
        return None, None, f"找不到日期欄或數量欄（偵測到：{list(df.columns)}）"
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[qty_col]  = pd.to_numeric(df[qty_col], errors="coerce")
    df = df.dropna(subset=[date_col, qty_col])
    df["ym"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby("ym")[qty_col].sum().reset_index()
    monthly.columns = ["ds", "y"]
    return monthly.sort_values("ds").reset_index(drop=True), xl.sheet_names[0], None

def run_prophet(train_df, periods, cp_scale, sn_scale):
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=cp_scale,
        seasonality_prior_scale=sn_scale,
    )
    m.fit(train_df)
    future = m.make_future_dataframe(periods=periods, freq="MS")
    return m.predict(future)

def calc_metrics(actual, predicted):
    mae  = np.mean(np.abs(actual - predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    return mae, mape, rmse

def grade(mape):
    if mape < 10:  return "🟢 優秀", "good-box", "預測準確度高，可信賴用於備料規劃"
    if mape < 20:  return "🟡 良好", "warn-box", "預測方向正確，建議搭配業務判斷使用"
    if mape < 50:  return "🟠 尚可", "warn-box", "資料波動偏大，建議搭配人工判斷，或累積更多月份資料"
    return "🔴 參考", "bad-box", "誤差率過高：資料月份不足或波動太劇烈，建議累積至少 36 個月資料後再使用"

def make_main_chart(monthly, fc, unit):
    hist_end = monthly["ds"].max()
    fc_hist  = fc[fc["ds"] <= hist_end]
    fc_pred  = fc[fc["ds"] >  hist_end]
    fig = go.Figure()
    # 信賴區間
    fig.add_trace(go.Scatter(
        x=pd.concat([fc_pred["ds"], fc_pred["ds"][::-1]]),
        y=pd.concat([fc_pred["yhat_upper"], fc_pred["yhat_lower"][::-1]]),
        fill="toself", fillcolor="rgba(230,81,0,0.10)",
        line=dict(color="rgba(0,0,0,0)"), name="預測上下界", hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(x=monthly["ds"], y=monthly["y"],
        mode="lines+markers", name="歷史實績",
        line=dict(color="#1A1A1A", width=2), marker=dict(size=7, color="#2E7D32")))
    fig.add_trace(go.Scatter(x=fc_hist["ds"], y=fc_hist["yhat"],
        mode="lines", name="模型擬合",
        line=dict(color="#43A047", width=1.5, dash="dot"), opacity=0.8))
    fig.add_trace(go.Scatter(x=fc_pred["ds"], y=fc_pred["yhat"],
        mode="lines+markers", name="AI 預測",
        line=dict(color="#E65100", width=2.5),
        marker=dict(size=9, color="#E65100", symbol="diamond")))
    fig.add_vline(x=hist_end, line_dash="dash", line_color="#BDBDBD", line_width=1.5)
    fig.add_annotation(x=hist_end, y=1, yref="paper", text="預測起點",
        showarrow=False, font=dict(size=11, color="#757575"), yshift=10)
    fig.update_layout(
        title="月度出貨量：歷史趨勢 + AI 預測",
        xaxis_title="月份", yaxis_title=f"出貨量（{unit}）",
        hovermode="x unified", height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#F5F5F5"),
        yaxis=dict(showgrid=True, gridcolor="#F5F5F5"),
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig

def make_validation_chart(test_df, fc_test, unit):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.concat([fc_test["ds"], fc_test["ds"][::-1]]),
        y=pd.concat([fc_test["yhat_upper"], fc_test["yhat_lower"][::-1]]),
        fill="toself", fillcolor="rgba(21,101,192,0.10)",
        line=dict(color="rgba(0,0,0,0)"), name="預測上下界", hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(x=test_df["ds"], y=test_df["y"],
        mode="lines+markers", name="真實值（測試集）",
        line=dict(color="#1A1A1A", width=2.5), marker=dict(size=10, color="#C62828")))
    fig.add_trace(go.Scatter(x=fc_test["ds"], y=fc_test["yhat"],
        mode="lines+markers", name="模型預測值",
        line=dict(color="#1565C0", width=2.5),
        marker=dict(size=10, color="#1565C0", symbol="diamond")))
    fig.update_layout(
        title="模型驗證：預測值 vs 真實值",
        xaxis_title="月份", yaxis_title=f"出貨量（{unit}）",
        hovermode="x unified", height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#F5F5F5"),
        yaxis=dict(showgrid=True, gridcolor="#F5F5F5"),
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig

def to_excel_download(monthly, fc):
    hist_end = monthly["ds"].max()
    pred = fc[fc["ds"] > hist_end][["ds","yhat","yhat_lower","yhat_upper"]].copy()
    pred.columns = ["預測月份","預測值","預測下界","預測上界"]
    pred["預測月份"] = pred["預測月份"].dt.strftime("%Y-%m")
    for c in ["預測值","預測下界","預測上界"]:
        pred[c] = pred[c].clip(lower=0).round(0).astype(int)
    hist = monthly.copy(); hist.columns = ["月份","實際出貨量"]
    hist["月份"] = hist["月份"].dt.strftime("%Y-%m")
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        hist.to_excel(w, sheet_name="歷史資料", index=False)
        pred.to_excel(w, sheet_name="AI預測結果", index=False)
    return buf.getvalue()

# ── 主流程 ────────────────────────────────────────────────
if uploaded is None:
    st.markdown("<div class='warn-box'>📂 請先上傳 Excel 檔案</div>", unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    for col,icon,step,desc in zip([c1,c2,c3,c4],
        ["📂","⚙️","📈","📥"],
        ["上傳 Excel","設定參數","查看預測","下載結果"],
        ["ERP 匯出的出貨記錄","預測月數 / 模型調參","趨勢圖 + 驗證報告","Excel 預測報告"]):
        with col:
            st.markdown(f"""<div class='metric-card' style='text-align:center'>
            <div style='font-size:32px'>{icon}</div>
            <div style='font-weight:bold;color:#2E7D32;margin:6px 0'>{step}</div>
            <div class='metric-sub'>{desc}</div></div>""", unsafe_allow_html=True)
    st.stop()

monthly, sheet_name, err = load_and_aggregate(uploaded)
if err:
    st.error(f"❌ {err}"); st.stop()

n = len(monthly)
if n < test_months + 3:
    st.error(f"❌ 資料只有 {n} 個月，驗證集設為 {test_months} 個月太多，請減少驗證集月數"); st.stop()

# ── ② 資料概覽 ────────────────────────────────────────────
st.markdown("<div class='section-title'>② 資料概覽</div>", unsafe_allow_html=True)
c1,c2,c3,c4 = st.columns(4)
peak_month = monthly.loc[monthly["y"].idxmax(),"ds"].strftime("%Y-%m")
for col,label,val,sub,cls in zip([c1,c2,c3,c4],
    ["歷史月數","累計出貨量","月均出貨量","最高月份"],
    [f"{n} 個月", f"{int(monthly['y'].sum()):,}", f"{int(monthly['y'].mean()):,}", peak_month],
    ["可用訓練資料", unit_label, unit_label, f"{int(monthly['y'].max()):,} {unit_label}"],
    ["","blue","orange","red"]):
    with col:
        st.markdown(f"""<div class='metric-card {cls}'>
        <div class='metric-label'>{label}</div>
        <div class='metric-value'>{val}</div>
        <div class='metric-sub'>{sub}</div></div>""", unsafe_allow_html=True)

with st.expander("📋 查看月度明細"):
    d = monthly.copy(); d.columns = ["月份", f"出貨量（{unit_label}）"]
    d["月份"] = d["月份"].dt.strftime("%Y-%m")
    d[f"出貨量（{unit_label}）"] = d[f"出貨量（{unit_label}）"].apply(lambda x: f"{int(x):,}")
    st.dataframe(d, use_container_width=True, hide_index=True)

# ── ③ 模型驗證 ────────────────────────────────────────────
st.markdown("<div class='section-title'>③ 模型驗證（訓練集 vs 測試集）</div>", unsafe_allow_html=True)

train_df = monthly.iloc[:-test_months].copy()
test_df  = monthly.iloc[-test_months:].copy()

st.markdown(f"""
<div class='tip-box'>
📐 <b>驗證方式：</b>用前 <b>{len(train_df)} 個月</b>訓練模型，預測最後 <b>{test_months} 個月</b>，再跟真實值比較
</div>""", unsafe_allow_html=True)

with st.spinner("🔍 驗證模型中…"):
    fc_val = run_prophet(train_df, test_months, changepoint_scale, seasonality_scale)

fc_test = fc_val[fc_val["ds"].isin(test_df["ds"])].copy()
merged  = test_df.merge(fc_test[["ds","yhat","yhat_lower","yhat_upper"]], on="ds")

if len(merged) > 0:
    mae, mape, rmse = calc_metrics(merged["y"].values, merged["yhat"].values)
    grade_text, grade_cls, grade_desc = grade(mape)

    # 評分卡
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>整體評級</div>
        <div class='metric-value' style='font-size:22px'>{grade_text}</div>
        <div class='metric-sub'>依 MAPE 判斷</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card orange'>
        <div class='metric-label'>MAPE 平均誤差率</div>
        <div class='metric-value'>{mape:.1f}%</div>
        <div class='metric-sub'>越低越準，10% 以下為優秀</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='metric-card blue'>
        <div class='metric-label'>MAE 平均絕對誤差</div>
        <div class='metric-value'>{mae/1e6:.2f}M</div>
        <div class='metric-sub'>平均每月預測偏差量</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class='metric-card red'>
        <div class='metric-label'>RMSE 均方根誤差</div>
        <div class='metric-value'>{rmse/1e6:.2f}M</div>
        <div class='metric-sub'>對大誤差更敏感</div></div>""", unsafe_allow_html=True)

    st.markdown(f"<div class='{grade_cls}'>💬 <b>解讀：</b>{grade_desc}</div>", unsafe_allow_html=True)

    # 驗證圖
    st.plotly_chart(make_validation_chart(test_df, fc_test, unit_label), use_container_width=True)

    # 逐月比較表
    cmp = merged[["ds","y","yhat","yhat_lower","yhat_upper"]].copy()
    cmp["ds"] = cmp["ds"].dt.strftime("%Y-%m")
    cmp["誤差率"] = ((cmp["y"] - cmp["yhat"]).abs() / cmp["y"] * 100).round(1).astype(str) + "%"
    cmp["y"]          = cmp["y"].apply(lambda x: f"{int(x):,}")
    cmp["yhat"]       = cmp["yhat"].clip(lower=0).apply(lambda x: f"{int(x):,}")
    cmp["yhat_lower"] = cmp["yhat_lower"].clip(lower=0).apply(lambda x: f"{int(x):,}")
    cmp["yhat_upper"] = cmp["yhat_upper"].clip(lower=0).apply(lambda x: f"{int(x):,}")
    cmp.columns = ["月份","真實值","預測值","預測下界","預測上界","誤差率"]
    st.markdown("**逐月驗證比較：**")
    st.dataframe(cmp, use_container_width=True, hide_index=True)

# ── ④ 正式預測 ────────────────────────────────────────────
st.markdown("<div class='section-title'>④ 未來需求預測</div>", unsafe_allow_html=True)

with st.spinner("🤖 AI 預測中…"):
    fc_full = run_prophet(monthly, forecast_months, changepoint_scale, seasonality_scale)

st.plotly_chart(make_main_chart(monthly, fc_full, unit_label), use_container_width=True)

hist_end  = monthly["ds"].max()
pred_rows = fc_full[fc_full["ds"] > hist_end][["ds","yhat","yhat_lower","yhat_upper"]].copy()
pred_rows.columns = ["預測月份","預測值","預測下界（保守）","預測上界（樂觀）"]
pred_rows["預測月份"] = pred_rows["預測月份"].dt.strftime("%Y-%m")
for c in ["預測值","預測下界（保守）","預測上界（樂觀）"]:
    pred_rows[c] = pred_rows[c].clip(lower=0).round(0).astype(int).apply(lambda x: f"{x:,}")

st.markdown("**預測數字：**")
st.dataframe(pred_rows, use_container_width=True, hide_index=True)

st.markdown("""<div class='tip-box'>
💡 <b>備料建議：</b>以「預測下界」為安全庫存底線，「預測上界」為最大備料量，「預測值」為排程基準
</div>""", unsafe_allow_html=True)

# ── ⑤ 下載 ───────────────────────────────────────────────
st.markdown("<div class='section-title'>⑤ 下載預測報告</div>", unsafe_allow_html=True)
st.download_button(
    label="📥 下載 Excel 預測報告",
    data=to_excel_download(monthly, fc_full),
    file_name="需求預測結果.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)
st.caption("報告含：歷史資料 / AI預測結果（預測值、上下界）")
# end of file
