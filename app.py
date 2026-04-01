"""
Customer Churn Prediction Dashboard
-------------------------------------
Run: streamlit run app.py
Prereq: Run `python run_pipeline.py` before starting the app
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

# ─── PAGE CONFIG ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnRadar",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.stApp { background: #0a0e1a; color: #e2e8f0; }

[data-testid="stSidebar"] {
    background: #0d1226;
    border-right: 1px solid #1e2d4a;
}

[data-testid="metric-container"] {
    background: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 16px !important;
}
[data-testid="metric-container"] label,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] div,
[data-testid="stMetricLabel"] span {
    color: #cbd5e1 !important;
    font-size: 13px !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-weight: 600 !important;
    opacity: 1 !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"],
[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px !important;
    font-weight: 600;
}
[data-testid="stMetricDelta"] { font-size: 12px !important; }

.section-header {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #7c8fa8;
    margin: 24px 0 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid #1e2d4a;
}

.risk-high   { background: linear-gradient(135deg,#7f1d1d,#dc2626); color:white; padding:6px 16px; border-radius:999px; font-size:13px; font-weight:600; display:inline-block; }
.risk-medium { background: linear-gradient(135deg,#78350f,#d97706); color:white; padding:6px 16px; border-radius:999px; font-size:13px; font-weight:600; display:inline-block; }
.risk-low    { background: linear-gradient(135deg,#064e3b,#059669); color:white; padding:6px 16px; border-radius:999px; font-size:13px; font-weight:600; display:inline-block; }

.info-card {
    background: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 12px 0;
}

.main-title    { font-size:36px; font-weight:700; color:#f8fafc; letter-spacing:-0.02em; margin-bottom:4px; }
.main-subtitle { font-size:14px; color:#7c8fa8; letter-spacing:0.03em; }
.accent { color: #38bdf8; }

label { color: #cbd5e1 !important; font-size: 13px !important; font-weight: 500 !important; }
hr    { border-color: #1e2d4a; }

.stTabs [data-baseweb="tab-list"] {
    background:#111827; border-radius:10px; padding:4px; gap:4px; border:1px solid #1e2d4a;
}
.stTabs [data-baseweb="tab"]  { color:#64748b; border-radius:8px; font-size:13px; }
.stTabs [aria-selected="true"]{ background:#1e2d4a !important; color:#38bdf8 !important; }

[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stRadio"] div[data-testid="stMarkdownContainer"] p {
    color: #cbd5e1 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}
[data-testid="stRadio"] label:hover p {
    color: #38bdf8 !important;
}
</style>
""", unsafe_allow_html=True)


# ─── LOAD ARTIFACTS ──────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("models/model.pkl",    "rb") as f: model    = pickle.load(f)
    with open("models/scaler.pkl",   "rb") as f: scaler   = pickle.load(f)
    with open("models/features.pkl", "rb") as f: features = pickle.load(f)
    return model, scaler, features

@st.cache_data
def load_rfm():
    return pd.read_parquet("data/rfm_features.parquet")

try:
    model, scaler, features = load_model()
    rfm = load_rfm()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ─── HELPERS ─────────────────────────────────────────────────────────
def predict_churn(row_values: list) -> float:
    X    = np.array([row_values])
    X_sc = scaler.transform(X)
    return model.predict_proba(X_sc)[0][1]

def risk_badge(prob):
    if prob >= 0.65:
        return f'<span class="risk-high">🔴 HIGH RISK — {prob*100:.0f}%</span>'
    elif prob >= 0.35:
        return f'<span class="risk-medium">🟡 MEDIUM RISK — {prob*100:.0f}%</span>'
    else:
        return f'<span class="risk-low">🟢 LOW RISK — {prob*100:.0f}%</span>'

def plotly_gauge(prob):
    color = "#dc2626" if prob >= 0.65 else "#d97706" if prob >= 0.35 else "#059669"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={
            'suffix': '%',
            'font': {'size': 44, 'color': '#f8fafc', 'family': 'JetBrains Mono'}
        },
        gauge={
            'axis': {
                'range': [0, 100],
                'tickwidth': 1,
                'tickcolor': "#94a3b8",
                'tickfont': {'color': '#cbd5e1', 'size': 12}
            },
            'bar': {'color': color, 'thickness': 0.25},
            'bgcolor': "#111827",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 35],   'color': 'rgba(6,78,59,0.2)'},
                {'range': [35, 65],  'color': 'rgba(120,53,15,0.2)'},
                {'range': [65, 100], 'color': 'rgba(127,29,29,0.2)'},
            ],
            'threshold': {
                'line': {'color': color, 'width': 3},
                'thickness': 0.75,
                'value': prob * 100
            }
        },
        title={
            'text': "Churn Probability",
            'font': {'size': 13, 'color': '#64748b'}
        }
    ))

    fig.update_layout(
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        margin=dict(t=60, b=10, l=20, r=20),
        height=260
    )
    return fig

def dark_chart(fig, height=380):
    fig.update_layout(
        paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#cbd5e1", family="Space Grotesk", size=13),
        margin=dict(t=40, b=40, l=40, r=20), height=height,
        showlegend=True,
        legend=dict(bgcolor="#111827", bordercolor="#1e2d4a", borderwidth=1, font=dict(color="#cbd5e1", size=12)),
        hoverlabel=dict(
            bgcolor="#1e2d4a",
            bordercolor="#38bdf8",
            font=dict(color="#f1f5f9", size=13, family="Space Grotesk")
        )
    )
    fig.update_xaxes(gridcolor="#1e2d4a", linecolor="#1e2d4a", zerolinecolor="#1e2d4a", tickfont=dict(color="#cbd5e1", size=12), title_font=dict(color="#e2e8f0", size=13))
    fig.update_yaxes(gridcolor="#1e2d4a", linecolor="#1e2d4a", zerolinecolor="#1e2d4a", tickfont=dict(color="#cbd5e1", size=12), title_font=dict(color="#e2e8f0", size=13))
    return fig


# ─── SIDEBAR ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:8px 0 24px;'>
        <div style='font-size:22px;font-weight:700;color:#f8fafc;'>📡 ChurnRadar</div>
        <div style='font-size:12px;color:#475569;margin-top:4px;'>Online Retail Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    if not model_loaded:
        st.error("⚠️ Model not found!\n\nRun: `python run_pipeline.py` first.")
        st.stop()

    st.markdown('<div class="section-header">Navigation</div>', unsafe_allow_html=True)
    page = st.radio("", ["📊 Dashboard", "🔍 Predict Customer", "📧 Retention Actions"], label_visibility="collapsed")

    st.markdown('<div class="section-header">Dataset Info</div>', unsafe_allow_html=True)
    total   = len(rfm)
    churned = rfm['Churned'].sum()
    st.metric("Total Customers", f"{total:,}")
    st.metric("Churned", f"{churned:,}", f"{churned/total*100:.1f}%")
    st.metric("Active",  f"{total-churned:,}", f"{(total-churned)/total*100:.1f}%")

    st.markdown('<div class="section-header">Model</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:12px;color:#94a3b8;line-height:1.8;'>
    🌲 Random Forest<br>
    📏 200 estimators<br>
    ⚖️ Balanced class weights<br>
    🎯 RFM features
    </div>
    """, unsafe_allow_html=True)


# ─── HEADER ──────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom:32px;'>
    <div class='main-title'>Churn<span class='accent'>Radar</span></div>
    <div class='main-subtitle'>Customer Retention Intelligence Dashboard</div>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Total Customers", f"{len(rfm):,}")
    with c2:
        cr = rfm['Churned'].mean() * 100
        st.metric("Churn Rate", f"{cr:.1f}%")
    with c3: st.metric("Avg. Customer Value", f"£{rfm['Monetary'].mean():,.0f}")
    with c4: st.metric("Avg. Days Since Purchase", f"{rfm['Recency'].mean():.0f}d")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Recency Distribution — Active vs Churned</div>', unsafe_allow_html=True)
        fig = px.histogram(
            rfm, x="Recency", color="Churned",
            nbins=50, barmode="overlay", opacity=0.75,
            color_discrete_map={0: "#38bdf8", 1: "#dc2626"},
            labels={"Churned": "Status", "Recency": "Days Since Last Purchase"}
        )
        fig.update_traces(marker_line_width=0)
        fig.for_each_trace(lambda t: t.update(name="Active" if t.name == "0" else "Churned"))
        fig.add_vline(x=90, line_dash="dash", line_color="#f59e0b",
                      annotation_text="90d threshold", annotation_font_color="#f59e0b",
                      annotation_position="top right")
        st.plotly_chart(dark_chart(fig), use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Frequency vs Monetary</div>', unsafe_allow_html=True)
        sample = rfm.sample(min(800, len(rfm)), random_state=42)
        fig2 = px.scatter(
            sample, x="Frequency", y="Monetary",
            color=sample['Churned'].map({0: "Active", 1: "Churned"}),
            color_discrete_map={"Active": "#38bdf8", "Churned": "#dc2626"},
            size="Recency", size_max=18, opacity=0.7,
            labels={"color": "Status"}
        )
        st.plotly_chart(dark_chart(fig2), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
        imp_df = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=True)
        fig3 = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                      color='Importance', color_continuous_scale=['#1e3a5f', '#38bdf8'])
        fig3.update_layout(coloraxis_showscale=False)
        fig3.update_traces(marker_line_width=0)
        fig3.update_xaxes(title_text="Importance", title_font=dict(color="#e2e8f0", size=13), tickfont=dict(color="#cbd5e1", size=12))
        fig3.update_yaxes(title_text="Feature",    title_font=dict(color="#e2e8f0", size=13), tickfont=dict(color="#cbd5e1", size=12))
        st.plotly_chart(dark_chart(fig3, height=300), use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">RFM Segments</div>', unsafe_allow_html=True)
        rfm_plot = rfm.copy()
        rfm_plot['R'] = pd.qcut(rfm_plot['Recency'], 4, labels=[4,3,2,1]).astype(int)
        rfm_plot['F'] = pd.qcut(rfm_plot['Frequency'].rank(method='first'), 4, labels=[1,2,3,4]).astype(int)
        rfm_plot['M'] = pd.qcut(rfm_plot['Monetary'].rank(method='first'),  4, labels=[1,2,3,4]).astype(int)
        rfm_plot['RFM'] = rfm_plot['R'] + rfm_plot['F'] + rfm_plot['M']
        rfm_plot['Segment'] = rfm_plot['RFM'].apply(
            lambda s: "Champions" if s >= 10 else "Loyal" if s >= 7 else "At Risk" if s >= 5 else "Lost"
        )
        seg_counts = rfm_plot['Segment'].value_counts().reset_index()
        seg_counts.columns = ['Segment', 'Count']
        colors = {"Champions": "#38bdf8", "Loyal": "#818cf8", "At Risk": "#f59e0b", "Lost": "#dc2626"}
        fig4 = px.pie(seg_counts, values='Count', names='Segment',
                      color='Segment', color_discrete_map=colors, hole=0.55)
        fig4.update_traces(textfont_color='white', textfont_size=12,
                           marker=dict(line=dict(color='#0a0e1a', width=2)))
        fig4.update_layout(paper_bgcolor="#111827", plot_bgcolor="#111827",
                           font=dict(color="#e2e8f0", size=13), height=300,
                           margin=dict(t=20, b=20, l=20, r=20),
                           legend=dict(bgcolor="#111827", font=dict(color="#e2e8f0", size=13)))
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown('<div class="section-header">⚠️ High-Risk Active Customers (Top 20)</div>', unsafe_allow_html=True)
    X_all    = rfm[features].values
    X_all_sc = scaler.transform(X_all)
    rfm_copy = rfm.copy()
    rfm_copy['ChurnProb'] = model.predict_proba(X_all_sc)[:, 1]

    hr = rfm_copy[rfm_copy['Churned'] == 0].sort_values('ChurnProb', ascending=False).head(20)
    hr_display = hr[['CustomerID', 'Recency', 'Frequency', 'Monetary', 'ChurnProb']].copy()
    hr_display['Monetary']  = hr_display['Monetary'].map('£{:,.2f}'.format)
    hr_display['ChurnProb'] = hr_display['ChurnProb'].map('{:.1%}'.format)
    hr_display.columns = ['Customer ID', 'Recency (days)', 'Frequency', 'Monetary Value', 'Churn Probability']
    st.dataframe(hr_display, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT CUSTOMER
# ════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Customer":

    tab1, tab2 = st.tabs(["🔎 Existing Customer Lookup", "✏️ Manual Input"])

    with tab1:
        st.markdown('<div class="section-header">Search by Customer ID</div>', unsafe_allow_html=True)
        cust_ids    = rfm['CustomerID'].dropna().astype(int).sort_values().tolist()
        selected_id = st.selectbox("Select Customer ID", cust_ids, format_func=lambda x: f"Customer #{int(x)}")

        if selected_id:
            row      = rfm[rfm['CustomerID'] == selected_id].iloc[0]
            row_vals = [row.get(f, 0) for f in features]
            prob     = predict_churn(row_vals)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown(f"""
                <div class="info-card">
                    <div style='font-size:11px;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:16px;'>
                        Customer Profile
                    </div>
                    <table style='width:100%;border-collapse:collapse;'>
                        <tr><td style='color:#64748b;padding:6px 0;font-size:13px;'>Customer ID</td>
                            <td style='color:#f1f5f9;font-family:JetBrains Mono;font-size:13px;text-align:right;'>#{int(selected_id)}</td></tr>
                        <tr><td style='color:#64748b;padding:6px 0;font-size:13px;'>Recency</td>
                            <td style='color:#f1f5f9;font-family:JetBrains Mono;font-size:13px;text-align:right;'>{int(row['Recency'])} days</td></tr>
                        <tr><td style='color:#64748b;padding:6px 0;font-size:13px;'>Frequency</td>
                            <td style='color:#f1f5f9;font-family:JetBrains Mono;font-size:13px;text-align:right;'>{int(row['Frequency'])} orders</td></tr>
                        <tr><td style='color:#64748b;padding:6px 0;font-size:13px;'>Monetary Value</td>
                            <td style='color:#38bdf8;font-family:JetBrains Mono;font-size:13px;text-align:right;'>£{row['Monetary']:,.2f}</td></tr>
                        <tr><td style='color:#64748b;padding:6px 0;font-size:13px;'>Status</td>
                            <td style='text-align:right;'>{"🔴 Churned" if row['Churned'] else "🟢 Active"}</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"**Risk:** {risk_badge(prob)}", unsafe_allow_html=True)

                st.markdown('<div class="section-header" style="margin-top:20px;">Recommended Action</div>', unsafe_allow_html=True)
                if prob >= 0.65:
                    st.error("🚨 **Immediate action required!**\n\n• Send win-back offer\n• Provide 15–25% discount\n• Contact customer via account manager")
                elif prob >= 0.35:
                    st.warning("⚠️ **Monitor closely**\n\n• Send engagement email\n• Add to loyalty program\n• Follow up within 2 weeks")
                else:
                    st.success("✅ **Customer is healthy**\n\n• Maintain regular communication\n• Try upsell / cross-sell")

            with col2:
                st.plotly_chart(plotly_gauge(prob), use_container_width=True)

                st.markdown('<div class="section-header">vs. Average Customer</div>', unsafe_allow_html=True)
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(
                    name='This Customer',
                    x=['Recency', 'Frequency', 'Monetary (£)'],
                    y=[row['Recency'], row['Frequency'], round(row['Monetary'], 0)],
                    marker_color='#38bdf8', marker_line_width=0
                ))
                fig_bar.add_trace(go.Bar(
                    name='Average',
                    x=['Recency', 'Frequency', 'Monetary (£)'],
                    y=[round(rfm['Recency'].mean(), 0),
                       round(rfm['Frequency'].mean(), 0),
                       round(rfm['Monetary'].mean(), 0)],
                    marker_color='#334155', marker_line_width=0
                ))
                fig_bar.update_layout(barmode='group')
                st.plotly_chart(dark_chart(fig_bar, height=280), use_container_width=True)

    with tab2:
        st.markdown('<div class="section-header">Enter values → Predict</div>', unsafe_allow_html=True)
        st.caption("Useful for new customers — Prediction works even for customers not present in the dataset")

        col1, col2 = st.columns(2)
        with col1:
            recency   = st.slider("📅 Recency (days since last purchase)", 1, 400, 60)
            frequency = st.slider("🔁 Frequency (number of orders)", 1, 500, 30)
            monetary  = st.number_input("💷 Monetary Value (£)", 0.0, 300000.0, 800.0, step=50.0)
        with col2:
            extra_vals = []
            remaining  = [f for f in features if f not in ['Recency', 'Frequency', 'Monetary']]
            for feat in remaining:
                val = st.number_input(f"{feat}", 0.0, 10000.0, 50.0, step=10.0)
                extra_vals.append(val)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮 Predict Churn Risk", use_container_width=True, type="primary"):
            all_vals = []
            ei = 0
            for f in features:
                if f == 'Recency':     all_vals.append(recency)
                elif f == 'Frequency': all_vals.append(frequency)
                elif f == 'Monetary':  all_vals.append(monetary)
                else:
                    all_vals.append(extra_vals[ei]); ei += 1

            prob = predict_churn(all_vals)

            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plotly_gauge(prob), use_container_width=True)
            with col2:
                st.markdown("<br><br>", unsafe_allow_html=True)
                st.markdown(f"### {risk_badge(prob)}", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

                if prob >= 0.65:
                    st.error("Customer is likely to churn. Take immediate retention action.")
                elif prob >= 0.35:
                    st.warning("Customer may churn. Apply proactive engagement strategies.")
                else:
                    st.success("Customer is loyal. Maintain regular engagement.")

                st.markdown('<div class="section-header" style="margin-top:16px;">Key signals</div>', unsafe_allow_html=True)
                if recency > 90:   st.markdown(f"⬆️ High recency ({recency} days) — churn indicator")
                if recency < 30:   st.markdown(f"✅ Recent purchase ({recency} days ago)")
                if frequency < 15: st.markdown(f"⬇️ Low frequency ({frequency} orders)")
                if frequency > 50: st.markdown(f"✅ High frequency ({frequency} orders)")
                if monetary < 300: st.markdown(f"⬇️ Low spend (£{monetary:.0f})")


# ════════════════════════════════════════════════════════════════════
# PAGE 3 — RETENTION ACTIONS
# ════════════════════════════════════════════════════════════════════
elif page == "📧 Retention Actions":

    st.markdown("""
    <div style='margin-bottom:32px;'>
        <div class='main-title'>Retention <span class='accent'>Actions</span></div>
        <div class='main-subtitle'>Auto-generate win-back email templates for high-risk customers</div>
    </div>
    """, unsafe_allow_html=True)

    X_all    = rfm[features].values
    X_all_sc = scaler.transform(X_all)
    rfm_ret  = rfm.copy()
    rfm_ret['ChurnProb'] = model.predict_proba(X_all_sc)[:, 1]
    active_hr = rfm_ret[rfm_ret['Churned'] == 0].sort_values('ChurnProb', ascending=False)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="section-header">Select Customer</div>', unsafe_allow_html=True)
        top_ids = active_hr.head(50)['CustomerID'].astype(int).tolist()
        sel_id  = st.selectbox("High-Risk Customer", top_ids, format_func=lambda x: f"Customer #{x}")
        row     = active_hr[active_hr['CustomerID'] == sel_id].iloc[0]
        prob    = row['ChurnProb']

        st.markdown(f"""
        <div class="info-card" style="margin-top:16px;">
            <div style='font-size:10px;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:12px;'>Customer Snapshot</div>
            <table style='width:100%;border-collapse:collapse;font-size:13px;'>
                <tr><td style='color:#64748b;padding:5px 0;'>Churn Risk</td>
                    <td style='text-align:right;'>{risk_badge(prob)}</td></tr>
                <tr><td style='color:#64748b;padding:5px 0;'>Recency</td>
                    <td style='color:#f1f5f9;font-family:JetBrains Mono;text-align:right;'>{int(row['Recency'])} days</td></tr>
                <tr><td style='color:#64748b;padding:5px 0;'>Frequency</td>
                    <td style='color:#f1f5f9;font-family:JetBrains Mono;text-align:right;'>{int(row['Frequency'])} orders</td></tr>
                <tr><td style='color:#64748b;padding:5px 0;'>Lifetime Value</td>
                    <td style='color:#38bdf8;font-family:JetBrains Mono;text-align:right;'>£{row['Monetary']:,.0f}</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">Email Settings</div>', unsafe_allow_html=True)
        discount = st.slider("Discount %", 5, 40, 20 if prob >= 0.65 else 10)
        tone     = st.selectbox("Tone", ["Friendly", "Urgent", "Premium"])

    with col2:
        st.markdown('<div class="section-header">Generated Email Template</div>', unsafe_allow_html=True)

        if prob >= 0.65:
            subject_base = f"We miss you! Here's {discount}% just for you 🎁"
        elif prob >= 0.35:
            subject_base = f"A special thank-you — {discount}% inside"
        else:
            subject_base = f"Exclusive loyalty reward — {discount}% off"

        if tone == "Friendly":
            subject    = "😊 " + subject_base
            greeting   = "Hey there,"
            opening    = f"We noticed it's been a little while since your last visit — and honestly, we miss you! So we thought, why not make it worth your while with a special {discount}% off just for you?"
            body_extra = f"You've been an amazing customer with {int(row['Frequency'])} orders and £{row['Monetary']:,.0f} spent — that means a lot to us. 🙏"
            closing    = "Hope to see you back soon!"
            urgency    = "No pressure — but this offer won't last forever 😄"
            cta        = f"Grab My {discount}% Off 🎉"
            cta_color  = "#38bdf8"

        elif tone == "Urgent":
            subject    = "⚡ " + subject_base + " — EXPIRES IN 48HRS"
            greeting   = "Don't miss out —"
            opening    = f"Your exclusive {discount}% discount is waiting — but it expires in 48 hours. We'd hate for you to miss it."
            body_extra = f"As a customer with {int(row['Frequency'])} purchases and £{row['Monetary']:,.0f} in lifetime value, this offer was created specifically for YOU."
            closing    = "Act now before it's gone."
            urgency    = "⏰ This offer expires in 48 hours. No extensions."
            cta        = f"CLAIM {discount}% OFF NOW →"
            cta_color  = "#dc2626"

        else:  # Premium
            subject    = "✨ " + subject_base + " — Exclusively Yours"
            greeting   = "Dear Valued Member,"
            opening    = f"As one of our most distinguished customers, we are pleased to extend an exclusive {discount}% privilege — available only to a select few."
            body_extra = f"Your remarkable journey with us — {int(row['Frequency'])} purchases totalling £{row['Monetary']:,.0f} — places you among our most valued patrons."
            closing    = "We look forward to welcoming you back."
            urgency    = "This exclusive privilege is reserved for you alone."
            cta        = f"Accept My Exclusive {discount}% Privilege"
            cta_color  = "#818cf8"

        email_html = f"""
        <div class="info-card" style="font-family:'Space Grotesk',sans-serif;">
            <div style='font-size:10px;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:16px;'>📨 Email Preview — {tone} Tone</div>
            <div style='border-bottom:1px solid #1e2d4a;padding-bottom:12px;margin-bottom:16px;'>
                <span style='color:#64748b;font-size:12px;'>To: </span>
                <span style='color:#cbd5e1;font-size:13px;'>customer_{int(sel_id)}@example.com</span><br>
                <span style='color:#64748b;font-size:12px;'>Subject: </span>
                <span style='color:{cta_color};font-size:13px;font-weight:600;'>{subject}</span>
            </div>
            <div style='color:#94a3b8;font-size:13px;line-height:1.9;'>
                <p style='color:#e2e8f0;margin-bottom:12px;font-weight:600;'>{greeting}</p>
                <p style='margin-bottom:12px;'>{opening}</p>
                <p style='margin-bottom:16px;'>{body_extra}</p>
                <div style='background:#1e2d4a;border-left:3px solid {cta_color};padding:16px;border-radius:0 8px 8px 0;margin:16px 0;'>
                    <div style='font-size:24px;font-weight:700;color:{cta_color};font-family:JetBrains Mono;'>{discount}% OFF</div>
                    <div style='color:#94a3b8;font-size:12px;margin-top:4px;'>Applied automatically at checkout</div>
                    <div style='font-size:13px;color:#f59e0b;margin-top:8px;font-weight:600;'>{urgency}</div>
                </div>
                <p style='margin-bottom:20px;'>{closing}</p>
                <div style='background:{cta_color};color:#0a0e1a;padding:12px 24px;border-radius:8px;
                            text-align:center;font-weight:700;font-size:14px;display:inline-block;'>
                    {cta}
                </div>
                <p style='margin-top:20px;'>Warm regards,<br>
                <strong style='color:#e2e8f0;'>The ChurnRadar Retention Team</strong></p>
            </div>
        </div>
        """
        st.markdown(email_html, unsafe_allow_html=True)
