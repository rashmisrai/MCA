import streamlit as st
import numpy as np
import pickle
import os
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import io
import time
import uuid
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


# --- Colorful gauge helpers ---
def _hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def _rgb_to_hex(rgb):
    return '#%02x%02x%02x' % rgb

def _interp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))

def make_gradient_steps(n=100):
    # gradient from green -> yellow -> red
    g = _hex_to_rgb('#1b998b')
    y = _hex_to_rgb('#ffb703')
    r = _hex_to_rgb('#d62828')
    steps = []
    for i in range(n):
        pos = i / float(n - 1)
        # first half green->yellow, second half yellow->red
        if pos <= 0.5:
            t = pos / 0.5
            col = _interp_color(g, y, t)
        else:
            t = (pos - 0.5) / 0.5
            col = _interp_color(y, r, t)
        hexc = _rgb_to_hex(col)
        start = i * (100.0 / n)
        end = (i + 1) * (100.0 / n)
        steps.append({'range': [start, end], 'color': hexc})
    return steps

def make_gauge_fig(value):
    steps = make_gradient_steps(120)
    fig = go.Figure(go.Indicator(
        mode='gauge+number',
        value=float(value),
        number={'suffix': '%', 'font': {'size': 44, 'color': '#f7fbff'}},
        gauge={
            'axis': {'range': [0, 100], 'tickmode': 'array', 'tickvals': [0, 20, 40, 60, 80, 100], 'tickcolor': '#cfe9ff'},
            'bar': {'color': 'rgba(0,0,0,0)'},
            'steps': steps,
            'threshold': {'line': {'color': '#ffffff', 'width': 4}, 'thickness': 0.75, 'value': float(value)},
        },
        title={'text': '<b>Default Probability</b>', 'font': {'size': 18, 'color': '#e6eef8'}}
    ))
    fig.update_layout(
        margin={'t': 40, 'b': 20, 'l': 20, 'r': 20},
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': '#e6eef8'},
        # give the gauge a subtle glow effect using shapes
        shapes=[{
            'type': 'circle', 'xref': 'paper', 'yref': 'paper',
            'x0': 0.05, 'x1': 0.95, 'y0': 0.05, 'y1': 0.95,
            'fillcolor': 'rgba(43,140,190,0.03)', 'layer': 'below', 'line': {'width': 0}
        }]
    )
    return fig


model = None
scaler = None
try:
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
except Exception as e:
    # If model not available, show a clear message later and avoid blank page
    model = None
    scaler = None
    load_error = str(e)

st.set_page_config(page_title="Credit Card Default Prediction", layout="wide")

st.markdown(
        """
        <div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:6px'>
            <div>
                <div style='font-size:34px;font-weight:900;color:#fff;line-height:1'>💳 Credit Card Default Prediction</div>
                <div style='font-size:14px;color:#d7eaf6;margin-top:6px'>Fast, explainable default scoring — prepared by <strong>Rashmi Rai</strong></div>
            </div>
            <div style='text-align:right;color:#dbeafe'>
                <div style='font-size:12px'>Live demo</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
)

# If model failed to load, show friendly error and stop to avoid blank UI
if model is None or scaler is None:
    st.error("Model or scaler not found or failed to load. Please run `train_model.py` to generate `model.pkl` and `scaler.pkl`.")
    if 'load_error' in globals():
        st.caption(f"Load error: {load_error}")
    st.stop()
 
# --- Simple, safe styling to ensure UI renders correctly ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    /* Base app background: subtle multi-stop gradient */
    .stApp { background: linear-gradient(120deg,#041018 0%, #071a24 35%, #02121a 100%); color: #e9f0fb; font-family: 'Inter', sans-serif; padding: 18px 24px; }

    /* Card visuals: soft glass with alternating feel */
    .card { background: linear-gradient(180deg, rgba(255,255,255,0.01), rgba(255,255,255,0.015)); border-radius:12px; padding:16px; border:1px solid rgba(255,255,255,0.03); box-shadow: 0 6px 20px rgba(3,10,17,0.6); }
    .card-alt { background: linear-gradient(180deg, rgba(120,84,255,0.02), rgba(3,10,17,0.02)); }
    .section-title { color: #ffd1ea; font-weight:700; letter-spacing:0.2px }

    /* Primary / Accent colors */
    :root { --accent1: #ff6b81; --accent2: #7c83fd; --teal: #00c6ff; --neon: #00fff0; --lime: #a8ff60; }

    /* Buttons: vibrant gradient + subtle hover transition */
    .stButton>button {
        background: linear-gradient(90deg,var(--accent1), var(--accent2));
        color:white; border-radius:12px; padding:10px 16px; font-weight:700;
        box-shadow: 0 8px 24px rgba(124,131,253,0.12);
        transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
    }
    .stButton>button:hover { transform: translateY(-3px); box-shadow: 0 14px 40px rgba(124,131,253,0.18); filter:brightness(1.03); }

    /* Small secondary actions */
    .stDownloadButton>button { background: linear-gradient(90deg,#00c6ff,#0072ff); border-radius:10px }

    /* Result box with neon accent strip */
    .result-box { background: linear-gradient(90deg, rgba(255,255,255,0.02), rgba(3,10,17,0.15)); color:#f7fbff; padding:16px; border-radius:12px; border-left:4px solid var(--teal); }

    /* fixed small-card styles + responsive hide on narrow viewports */
    .fixed-small-card { position: fixed; top: 88px; right: 28px; z-index: 1000; }
    .fixed-small-card .small-card-inner { background:linear-gradient(180deg, rgba(255,255,255,0.015), rgba(120,84,255,0.02)); border-radius:12px; padding:12px 14px; min-width:160px; text-align:right; border:1px solid rgba(255,255,255,0.03); box-shadow:0 8px 30px rgba(12,18,30,0.6); }

    /* Hover micro-interaction for header icon / logo */
    .logo-icon:hover { transform: translateY(-4px); filter: drop-shadow(0 8px 20px rgba(124,131,253,0.2)); transition: transform 180ms ease; }

    /* Tooltip and helper popups */
    .stTooltip { background: linear-gradient(90deg,#ffd166,#00c6ff); color:#031019; border-radius:8px; padding:6px 8px }

    /* Responsive: hide floating small-card on phones */
    @media (max-width: 900px) {
        .fixed-small-card { display: none !important; }
        .stApp { padding-right: 12px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

 

# simple SVG-like logo header (text + round accent)
st.markdown(
        """
        <div style='display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:6px'>
            <div style='display:flex;align-items:center;gap:12px'>
                <!-- inline SVG logo -->
                <div style='width:56px;height:56px;border-radius:12px;background:linear-gradient(90deg,#00c6ff,#0072ff);display:flex;align-items:center;justify-content:center;box-shadow:0 10px 30px rgba(0,114,255,0.15)'>
                    <svg height='28' viewBox='0 0 24 24' width='28' xmlns='http://www.w3.org/2000/svg'><rect x='2' y='6' width='20' height='12' rx='2' fill='white'/><rect x='4' y='9' width='6' height='2' rx='1' fill='#0072ff'/></svg>
                </div>
                <div style='line-height:1'>
                    <div style='font-size:20px;font-weight:800;color:#e6eef8'>CreditRisk PRO</div>
                </div>
            </div>
            <div style='display:flex;align-items:center;gap:12px;flex-direction:column;align-items:flex-end'>
                <div style='text-align:right;color:#dbeafe;font-size:13px'>Signed in as<br><strong style='color:#ffffff'>Rashmi Rai</strong></div>
                    <div style='width:44px;height:44px;border-radius:50%;background:linear-gradient(90deg,#7afcff,#3b82f6);display:flex;align-items:center;justify-content:center;font-weight:700;color:#012'>RR</div>
                    </div>
                </div>
        </div>
        """,
        unsafe_allow_html=True,
)

# small dynamic stats card (right of header) - shows last prediction / running average
last_pred = st.session_state.get('last_pred', None)
preds = st.session_state.get('predictions', [])
avg_pred = (sum(preds)/len(preds)) if preds else None
if last_pred is not None or avg_pred is not None:
        avg_display = f"{avg_pred:.2f}%" if avg_pred is not None else "--"
        last_display = f"{last_pred:.2f}%" if last_pred is not None else "--"
        # Use a fixed-position small card to avoid overlapping the header and ensure responsiveness
        st.markdown(
                f"""
                <div style='position:fixed; top:88px; right:28px; z-index:1000;'>
                    <div style='background:rgba(255,255,255,0.02); border-radius:12px; padding:12px 14px; min-width:160px; text-align:right; border:1px solid rgba(255,255,255,0.03);'>
                        <div style='font-weight:800;color:#fff;font-size:16px'>{last_display}</div>
                        <div style='font-size:12px;color:#ffd1ea'>Last</div>
                        <div style='font-size:12px;color:#e6eef8;margin-top:6px'>Avg {avg_display}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
        )
    

# Sidebar with logo and app info
with st.sidebar:
    st.markdown(
        """
        <div style='padding:12px;border-radius:12px;background:linear-gradient(180deg,rgba(255,45,149,0.06),rgba(43,140,190,0.04));border:1px solid rgba(255,45,149,0.08);'>
            <div style='display:flex;align-items:center;gap:12px'>
                <div style='width:48px;height:48px;border-radius:12px;background:linear-gradient(90deg,#ff2d95,#2b8cbe);display:flex;align-items:center;justify-content:center;font-weight:800;color:#fff'>RR</div>
                <div style='line-height:1'>
                    <div style='font-weight:800'>CreditRisk PRO</div>
                    <div style='font-size:12px;color:#ffd1ea'>by Rashmi Rai</div>
                </div>
            </div>
            <div style='margin-top:10px;font-size:13px;color:#f3eef7'>Instant default scoring • Clean, fast decisions</div>
            <div style='display:flex;gap:8px;margin-top:10px'>
                <a href='mailto:rashmirai1092002@gmail.com' style='text-decoration:none;padding:8px 10px;border-radius:8px;background:linear-gradient(90deg,#ff2d95,#2b8cbe);color:white;font-weight:700;font-size:13px'>Contact</a>
                <a href='#' style='text-decoration:none;padding:8px 10px;border-radius:8px;border:1px solid rgba(255,45,149,0.08);color:#ffd1ea;font-weight:700;font-size:13px'>Docs</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**How to use**")
    st.markdown("Fill the customer details on the left, then click **Predict Default Risk**. Use the gauge and recommendation to make decisions.")
    st.markdown("---")
    st.markdown("**Legend**")
    st.markdown("- Green: Low risk\n- Yellow: Medium risk\n- Red: High risk")
    st.markdown("---")
    st.markdown("<div class='app-footer'>Contact: rashmirai1092002@gmail.com</div>", unsafe_allow_html=True)


data = pd.read_excel("dataset.xls")

# Rename known original columns to friendly names used in the UI
rename_map = {
    "LIMIT_BAL": "Credit_Limit",
    "SEX": "Gender",
    "EDUCATION": "Education_Level",
    "MARRIAGE": "Marital_Status",
    "AGE": "Age",
    "PAY_0": "Last_Payment_Status",
    "BILL_AMT1": "Last_Bill_Amount",
    "PAY_AMT1": "Last_Payment_Amount",
    "PAY_2": "Pay_2",
    "PAY_3": "Pay_3",
    "PAY_4": "Pay_4",
    "PAY_5": "Pay_5",
    "PAY_6": "Pay_6",
    "BILL_AMT2": "Bill_Amt_2",
    "BILL_AMT3": "Bill_Amt_3",
    "BILL_AMT4": "Bill_Amt_4",
    "BILL_AMT5": "Bill_Amt_5",
    "BILL_AMT6": "Bill_Amt_6",
    "PAY_AMT2": "Pay_Amt_2",
    "PAY_AMT3": "Pay_Amt_3",
    "PAY_AMT4": "Pay_Amt_4",
    "PAY_AMT5": "Pay_Amt_5",
    "PAY_AMT6": "Pay_Amt_6",
    "default payment next month": "Default",
}
data = data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns})

feature_cols = [
    "Credit_Limit",
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Age",
    "Last_Payment_Status",
    "Last_Bill_Amount",
    "Last_Payment_Amount",
    # advanced historical fields (optional)
    "Pay_2",
    "Pay_3",
    "Pay_4",
    "Pay_5",
    "Pay_6",
    "Bill_Amt_2",
    "Bill_Amt_3",
    "Bill_Amt_4",
    "Bill_Amt_5",
    "Bill_Amt_6",
    "Pay_Amt_2",
    "Pay_Amt_3",
    "Pay_Amt_4",
    "Pay_Amt_5",
    "Pay_Amt_6",
]

# If some preferred fields are missing, fall back to available numeric features
available_features = [c for c in feature_cols if c in data.columns]
if not available_features:
    available_features = list(data.columns[:-1])

# Categorical mapping (dataset uses numeric codes) — present friendly labels, map back to codes
gender_map = {1: "Male", 2: "Female"}
education_map = {1: "Grad School", 2: "University", 3: "High School", 4: "Others"}
marriage_map = {1: "Married", 2: "Single", 3: "Other"}

# reverse maps for converting UI selection into model input codes
rev_gender = {v: k for k, v in gender_map.items()}
rev_education = {v: k for k, v in education_map.items()}
rev_marriage = {v: k for k, v in marriage_map.items()}

# Layout: left for inputs, right for results
left_col, right_col = st.columns([2, 1])

with left_col:
    st.markdown("<div class='card'><h3 class='section-title'>Customer Details</h3></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    inputs = []
    # Presets for quick demos
    presets = {
        "Balanced (Low Risk)": {
            "Credit_Limit": 50000, "Gender": 1, "Education_Level": 2, "Marital_Status": 1, "Age": 35,
            "Last_Payment_Status": 0, "Last_Bill_Amount": 20000, "Last_Payment_Amount": 15000
        },
        "At-Risk (High Risk)": {
            "Credit_Limit": 20000, "Gender": 2, "Education_Level": 3, "Marital_Status": 2, "Age": 45,
            "Last_Payment_Status": 2, "Last_Bill_Amount": 40000, "Last_Payment_Amount": 2000
        },
        "Custom": None,
    }
    preset_choice = c2.selectbox("Quick profile", options=list(presets.keys()))
    # Credit Limit
    if "Credit_Limit" in available_features:
        col_series = data["Credit_Limit"]
        default = float(pd.to_numeric(col_series, errors="coerce").mean())
        credit_limit = c1.number_input("💳 Credit Limit", value=float(default), step=100.0)
        if preset_choice != "Custom":
            preset = presets[preset_choice]
            if preset is not None:
                credit_limit = float(preset["Credit_Limit"])
        inputs.append(credit_limit)
    # Gender (map to friendly labels if values look numeric)
    if "Gender" in available_features:
        if data["Gender"].dropna().apply(lambda x: isinstance(x, (int, float))).all():
            gender_options = [gender_map.get(int(v), str(int(v))) for v in sorted(data["Gender"].dropna().unique())]
            gender_label = c2.selectbox("🧑 Gender", options=gender_options)
            gender_val = rev_gender.get(gender_label, int(data["Gender"].dropna().unique()[0]))
        else:
            gender_label = c2.selectbox("🧑 Gender", options=list(data["Gender"].dropna().unique()))
            gender_val = gender_label
        if preset_choice != "Custom":
            preset = presets[preset_choice]
            if preset is not None:
                gender_val = preset["Gender"]
        inputs.append(gender_val)
    # Education
    if "Education_Level" in available_features:
        if data["Education_Level"].dropna().apply(lambda x: isinstance(x, (int, float))).all():
            edu_opts = [education_map.get(int(v), str(int(v))) for v in sorted(data["Education_Level"].dropna().unique())]
            edu_label = c1.selectbox("🎓 Education Level", options=edu_opts)
            edu_val = rev_education.get(edu_label, int(data["Education_Level"].dropna().unique()[0]))
        else:
            edu_label = c1.selectbox("🎓 Education Level", options=list(data["Education_Level"].dropna().unique()))
            edu_val = edu_label
        inputs.append(edu_val)
    # Marital Status
    if "Marital_Status" in available_features:
        if data["Marital_Status"].dropna().apply(lambda x: isinstance(x, (int, float))).all():
            mar_opts = [marriage_map.get(int(v), str(int(v))) for v in sorted(data["Marital_Status"].dropna().unique())]
            mar_label = c2.selectbox("💍 Marital Status", options=mar_opts)
            mar_val = rev_marriage.get(mar_label, int(data["Marital_Status"].dropna().unique()[0]))
        else:
            mar_label = c2.selectbox("💍 Marital Status", options=list(data["Marital_Status"].dropna().unique()))
            mar_val = mar_label
        inputs.append(mar_val)
    # Age
    if "Age" in available_features:
        col_series = data["Age"]
        amin = int(pd.to_numeric(col_series, errors="coerce").min() or 18)
        amax = int(pd.to_numeric(col_series, errors="coerce").max() or 80)
        default = int(pd.to_numeric(col_series, errors="coerce").mean())
        age_val = c1.slider("👵 Age", min_value=amin, max_value=amax, value=default)
        if preset_choice != "Custom":
            preset = presets[preset_choice]
            if preset is not None:
                age_val = preset["Age"]
        inputs.append(age_val)

    st.markdown("<div class='card' style='margin-top:12px'><h3 class='section-title'>Payment History</h3></div>", unsafe_allow_html=True)
    p1, p2 = st.columns(2)
    # Last Payment Status
    if "Last_Payment_Status" in available_features:
        pay_opts = sorted(data["Last_Payment_Status"].dropna().unique())
        pay_stat = p1.selectbox("📅 Last Month Payment Status", options=pay_opts)
        if preset_choice != "Custom":
            preset = presets[preset_choice]
            if preset is not None:
                pay_stat = preset["Last_Payment_Status"]
        inputs.append(int(pay_stat))
    # Last Bill Amount
    if "Last_Bill_Amount" in available_features:
        col_series = data["Last_Bill_Amount"]
        default = float(pd.to_numeric(col_series, errors="coerce").mean())
        bill_amt = p2.number_input("🧾 Last Month Bill Amount", value=float(default), step=50.0)
        if preset_choice != "Custom":
            preset = presets[preset_choice]
            if preset is not None:
                bill_amt = preset["Last_Bill_Amount"]
        inputs.append(bill_amt)
    # Last Payment Amount
    if "Last_Payment_Amount" in available_features:
        col_series = data["Last_Payment_Amount"]
        default = float(pd.to_numeric(col_series, errors="coerce").mean())
        pay_amt = p1.number_input("💸 Last Month Payment Amount", value=float(default), step=50.0)
        if preset_choice != "Custom":
            preset = presets[preset_choice]
            if preset is not None:
                pay_amt = preset["Last_Payment_Amount"]
        inputs.append(pay_amt)

    # Advanced historical payment fields (optional)
    show_advanced = st.checkbox("Show advanced payment history inputs", value=False)
    if show_advanced:
        with st.expander("Advanced payment & bill history", expanded=False):
            cols_a = st.columns(3)
            # payment status fields (Pay_2..Pay_6)
            pay_fields = [f for f in ["Pay_2", "Pay_3", "Pay_4", "Pay_5", "Pay_6"] if f in available_features]
            for i, f in enumerate(pay_fields):
                col = cols_a[i % 3]
                opts = None
                try:
                    opts = sorted(data[f].dropna().unique())
                except Exception:
                    opts = [0, 1, 2]
                val = col.selectbox(f"📅 {f}", options=opts, key=f)
                inputs.append(int(val))

            # bill amount fields
            bill_fields = [f for f in ["Bill_Amt_2", "Bill_Amt_3", "Bill_Amt_4", "Bill_Amt_5", "Bill_Amt_6"] if f in available_features]
            for i, f in enumerate(bill_fields):
                col = cols_a[i % 3]
                default = float(pd.to_numeric(data[f], errors="coerce").mean()) if f in data.columns else 0.0
                val = col.number_input(f"🧾 {f}", value=float(default), step=50.0, key=f)
                inputs.append(val)

            # payment amount fields
            pay_amt_fields = [f for f in ["Pay_Amt_2", "Pay_Amt_3", "Pay_Amt_4", "Pay_Amt_5", "Pay_Amt_6"] if f in available_features]
            for i, f in enumerate(pay_amt_fields):
                col = cols_a[i % 3]
                default = float(pd.to_numeric(data[f], errors="coerce").mean()) if f in data.columns else 0.0
                val = col.number_input(f"💸 {f}", value=float(default), step=50.0, key=f)
                inputs.append(val)

if st.button("Predict Default Risk"):
    # create result placeholders in the right column only when predicting
    with right_col:
        res_slot = st.empty()
        chart_slot = st.empty()
        info_slot = st.empty()

    
    
    
    
    
    
    
    # Build input DataFrame using available_features order so scaler receives the same ordering
    try:
        feature_order = list(scaler.feature_names_in_)
    except Exception:
        feature_order = available_features

    # convert input values to underlying numeric where possible
    row = {}
    for k, v in zip(available_features, inputs):
        row[k] = v

    input_df = pd.DataFrame([row])
    # ensure all columns in feature_order present; if missing, add zeros
    for c in feature_order:
        if c not in input_df.columns:
            input_df[c] = 0
    input_df = input_df[feature_order]

    # coerce to numeric
    input_df = input_df.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Align with scaler's feature order if available
    try:
        feature_order = list(scaler.feature_names_in_)
    except Exception:
        feature_order = input_df.columns.tolist()
    for c in feature_order:
        if c not in input_df.columns:
            input_df[c] = 0
    input_df = input_df[feature_order]

    scaled_data = scaler.transform(input_df)
    prob = model.predict_proba(scaled_data)[0][1] * 100

    # Risk level and recommendation
    if prob < 30:
        level = "LOW"
        rec = "Recommend: Approve credit with monitoring."
        st.markdown("<div class='result-box'><h3 style='color:#0f5132'>LOW RISK</h3><p>" + f"{prob:.2f}% — {rec}" + "</p></div>", unsafe_allow_html=True)
    elif prob < 60:
        level = "MEDIUM"
        rec = "Recommend: Manual review before decision."
        st.markdown("<div class='result-box'><h3 style='color:#b36b00'>MEDIUM RISK</h3><p>" + f"{prob:.2f}% — {rec}" + "</p></div>", unsafe_allow_html=True)
    else:
        level = "HIGH"
        rec = "Recommend: Decline or request collateral."
        st.markdown("<div class='result-box'><h3 style='color:#721c24'>HIGH RISK</h3><p>" + f"{prob:.2f}% — {rec}" + "</p></div>", unsafe_allow_html=True)

    # Result panel update (right column placeholders)
    with res_slot.container():
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"<h2 style='margin:0'>{prob:.2f}%</h2>", unsafe_allow_html=True)
        st.markdown(f"<p style='margin:0'>Default Probability</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Update session state with this prediction (store last and running average)
    preds = st.session_state.get('predictions', [])
    preds.append(prob)
    st.session_state['predictions'] = preds
    st.session_state['last_pred'] = prob
    st.session_state['avg_pred'] = sum(preds) / len(preds)

    # confetti / balloons for very low risk
    if prob < 30:
        try:
            st.balloons()
        except Exception:
            pass

    # Animated gauge: step from 0 to prob for a simple feel
    gauge_color = "#2b8cbe" if prob < 60 else ("#fdae61" if prob < 80 else "#d73027")
    try:
        for idx, v in enumerate(np.linspace(0, prob, 8)):
            fig_step = make_gauge_fig(v)
            # give each chart a unique key to avoid duplicate element id errors
            chart_slot.plotly_chart(fig_step, width='stretch', key=f"gauge_step_{int(time.time()*1000)}_{idx}")
            time.sleep(0.03)
        # final figure
        fig_gauge = make_gauge_fig(prob)
        chart_slot.plotly_chart(fig_gauge, width='stretch', key=f"gauge_final_{int(time.time()*1000)}")
    except Exception:
        # fall back to single static render using the gradient helper
        fig_gauge = make_gauge_fig(prob)
        chart_slot.plotly_chart(fig_gauge, width='stretch', key=f"gauge_fallback_{int(time.time()*1000)}")

    # attempt to capture gauge as PNG and embed into PDF
    gauge_png = None
    try:
        gauge_png = fig_gauge.to_image(format="png")
    except Exception:
        try:
            import kaleido  # type: ignore
            gauge_png = fig_gauge.to_image(format="png")
        except Exception:
            gauge_png = None

    # Additional summary
    info_slot.markdown(f"**Risk Level:** {level}")
    info_slot.markdown(f"**Decision Recommendation:** {rec}")

    # Build a downloadable PDF report (robust, with fallback)
    def build_pdf_bytes(inputs_list, features, prob_val, risk_level, recommendation, gauge_bytes=None):
        buf = io.BytesIO()
        try:
            c = canvas.Canvas(buf, pagesize=letter)
            w, h = letter
            # white background
            c.setFillColorRGB(1, 1, 1)
            c.rect(0, 0, w, h, fill=1)

            # Title
            c.setFillColorRGB(0, 0, 0)
            c.setFont("Helvetica-Bold", 18)
            c.drawString(40, h - 50, "CreditRisk PRO - Prediction Report")
            c.setFont("Helvetica", 9)
            c.drawString(40, h - 66, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            c.drawString(40, h - 80, "Prepared by: Rashmi Rai")

            # Inputs
            c.setFont("Helvetica-Bold", 12)
            c.drawString(40, h - 105, "Input Summary:")
            c.setFont("Helvetica", 10)
            y = h - 125
            for k, v in zip(features, inputs_list):
                c.drawString(48, y, f"- {k}: {v}")
                y -= 14

            # Results
            y -= 6
            c.setFont("Helvetica-Bold", 12)
            c.drawString(40, y, "Prediction Result:")
            y -= 18
            c.setFont("Helvetica", 10)
            c.drawString(48, y, f"Default Probability: {prob_val:.2f}%")
            y -= 14
            c.drawString(48, y, f"Risk Level: {risk_level}")
            y -= 14
            c.drawString(48, y, f"Recommendation: {recommendation}")

            # Embed gauge image if available
            if gauge_bytes:
                try:
                    from reportlab.lib.utils import ImageReader
                    img = ImageReader(io.BytesIO(gauge_bytes))
                    # place image at top-right
                    c.drawImage(img, 360, h - 220, width=180, height=120, mask='auto')
                except Exception:
                    pass

            c.showPage()
            c.save()
            buf.seek(0)
            data = buf.getvalue()
            buf.close()
            return data
        except Exception:
            try:
                buf.close()
            except Exception:
                pass
            return None

    pdf_bytes = build_pdf_bytes(inputs, available_features, prob, level, rec, gauge_png)
    if not pdf_bytes:
        # fallback: very small PDF with minimal text
        fb = io.BytesIO()
        c = canvas.Canvas(fb, pagesize=letter)
        c.setFont("Helvetica", 12)
        c.drawString(40, 750, "CreditRisk PRO - Prediction Report")
        c.drawString(40, 730, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        c.drawString(40, 700, "Error: Detailed report generation failed. Please try again.")
        c.showPage(); c.save(); fb.seek(0)
        pdf_bytes = fb.getvalue()

    st.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name="prediction_report.pdf",
        mime="application/pdf",
        key=f"download_{int(datetime.now().timestamp())}",
    )
