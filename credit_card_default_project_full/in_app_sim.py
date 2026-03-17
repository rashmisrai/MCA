import pickle
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import io
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

print("Loading model and scaler...")
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

data = pd.read_excel("dataset.xls")

# minimal rename map used by the app
rename_map = {
    "LIMIT_BAL": "Credit_Limit",
    "SEX": "Gender",
    "EDUCATION": "Education_Level",
    "MARRIAGE": "Marital_Status",
    "AGE": "Age",
    "PAY_0": "Last_Payment_Status",
    "BILL_AMT1": "Last_Bill_Amount",
    "PAY_AMT1": "Last_Payment_Amount",
}
data = data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns})

feature_cols = [
    "Credit_Limit","Gender","Education_Level","Marital_Status","Age",
    "Last_Payment_Status","Last_Bill_Amount","Last_Payment_Amount",
]

available_features = [c for c in feature_cols if c in data.columns]
if not available_features:
    available_features = list(data.columns[:-1])

# build a balanced preset input similar to the app
preset = {
    "Credit_Limit": float(pd.to_numeric(data["Credit_Limit"], errors="coerce").mean()) if "Credit_Limit" in data.columns else 50000,
    "Gender": int(data["Gender"].dropna().unique()[0]) if "Gender" in data.columns else 1,
    "Education_Level": int(data["Education_Level"].dropna().unique()[0]) if "Education_Level" in data.columns else 2,
    "Marital_Status": int(data["Marital_Status"].dropna().unique()[0]) if "Marital_Status" in data.columns else 1,
    "Age": int(pd.to_numeric(data["Age"], errors="coerce").mean()) if "Age" in data.columns else 35,
    "Last_Payment_Status": int(data["Last_Payment_Status"].dropna().unique()[0]) if "Last_Payment_Status" in data.columns else 0,
    "Last_Bill_Amount": float(pd.to_numeric(data["Last_Bill_Amount"], errors="coerce").mean()) if "Last_Bill_Amount" in data.columns else 20000,
    "Last_Payment_Amount": float(pd.to_numeric(data["Last_Payment_Amount"], errors="coerce").mean()) if "Last_Payment_Amount" in data.columns else 15000,
}

row = {k: preset.get(k, 0) for k in available_features}
input_df = pd.DataFrame([row])

try:
    feature_order = list(scaler.feature_names_in_)
except Exception:
    feature_order = available_features

for c in feature_order:
    if c not in input_df.columns:
        input_df[c] = 0
input_df = input_df[feature_order]
input_df = input_df.apply(pd.to_numeric, errors="coerce").fillna(0)

scaled = scaler.transform(input_df)
prob = model.predict_proba(scaled)[0][1] * 100
print(f"Predicted probability: {prob:.2f}%")

# build gauge and export PNG
fig = go.Figure(go.Indicator(mode="gauge+number", value=prob, number={'suffix':'%'},
                             gauge={'axis': {'range': [0, 100]}, 'bar': {'color':'#2b8cbe'}},
                             title={'text': "Default Probability"}))
fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color':'#000'})
try:
    png = fig.to_image(format="png")
    print("Gauge PNG size:", len(png))
except Exception as e:
    print("Could not export gauge to PNG:", e)
    png = None

def build_pdf_bytes(inputs_list, features, prob_val, risk_level, recommendation, gauge_bytes=None):
    buf = io.BytesIO()
    try:
        c = canvas.Canvas(buf, pagesize=letter)
        w, h = letter
        c.setFont("Helvetica-Bold", 18)
        c.drawString(40, h - 50, "CreditRisk PRO - Prediction Report")
        c.setFont("Helvetica", 9)
        c.drawString(40, h - 66, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        c.drawString(40, h - 80, "Prepared by: Rashmi Rai")
        c.setFont("Helvetica-Bold", 12)
        c.drawString(40, h - 105, "Input Summary:")
        c.setFont("Helvetica", 10)
        y = h - 125
        for k, v in zip(features, inputs_list):
            c.drawString(48, y, f"- {k}: {v}")
            y -= 14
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
        if gauge_bytes:
            try:
                from reportlab.lib.utils import ImageReader
                img = ImageReader(io.BytesIO(gauge_bytes))
                c.drawImage(img, 360, h - 220, width=180, height=120, mask='auto')
            except Exception:
                pass
        c.showPage(); c.save(); buf.seek(0); data = buf.getvalue(); buf.close(); return data
    except Exception:
        try:
            buf.close()
        except Exception:
            pass
        return None

level = "LOW" if prob < 30 else ("MEDIUM" if prob < 60 else "HIGH")
rec = "Approve with monitoring" if level == "LOW" else ("Manual review" if level == "MEDIUM" else "Decline or collateral")

pdf_bytes = build_pdf_bytes([row.get(f, 0) for f in feature_order], feature_order, prob, level, rec, png)
out = 'prediction_inapp.pdf'
with open(out, 'wb') as f:
    f.write(pdf_bytes if pdf_bytes else b'')
import os
print('Wrote', out, 'size=', os.path.getsize(out) if os.path.exists(out) else 'missing')
