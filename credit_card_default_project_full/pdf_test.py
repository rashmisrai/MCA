import pickle
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import io
from datetime import datetime

print('Loading model and scaler...')
model = pickle.load(open('model.pkl','rb'))
scaler = pickle.load(open('scaler.pkl','rb'))

# Try to derive feature order
try:
    features = list(scaler.feature_names_in_)
except Exception:
    # fallback to some common names used in app
    features = ['Credit_Limit','Gender','Education_Level','Marital_Status','Age','Last_Payment_Status','Last_Bill_Amount','Last_Payment_Amount']

print('Features used for test:', features)

# Create a representative input (median-ish)
row = {}
for f in features:
    if 'Gender' in f or 'Education' in f or 'Marital' in f or 'Payment_Status' in f:
        row[f] = 1
    elif 'Age' in f:
        row[f] = 35
    else:
        row[f] = 20000

input_df = pd.DataFrame([row])[features]
input_df = input_df.apply(pd.to_numeric, errors='coerce').fillna(0)

scaled = scaler.transform(input_df)
prob = model.predict_proba(scaled)[0][1] * 100
print(f'Predicted probability: {prob:.2f}%')

# Make Plotly gauge
fig = go.Figure(go.Indicator(
    mode='gauge+number', value=prob, number={'suffix':'%'},
    gauge={'axis':{'range':[0,100]}, 'bar':{'color':'#ff2d95'},
           'steps':[{'range':[0,30],'color':'#1b998b'},{'range':[30,60],'color':'#ffb703'},{'range':[60,100],'color':'#d62828'}]},
    title={'text':'Default Probability'}))
fig.update_layout(paper_bgcolor='white', font={'color':'#111'})

print('Exporting gauge to PNG via kaleido...')
img_bytes = fig.to_image(format='png')
print('PNG size bytes =', len(img_bytes) if img_bytes else 'None')

# Build PDF
pdf_path = 'test_report.pdf'
buf = io.BytesIO()
c = canvas.Canvas(buf, pagesize=letter)
w,h = letter
c.setFont('Helvetica-Bold', 16)
c.drawString(40, h-50, 'CreditRisk PRO - Test Report')
c.setFont('Helvetica', 10)
c.drawString(40, h-66, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')

c.setFont('Helvetica-Bold', 12)
c.drawString(40, h-100, 'Input Summary:')
c.setFont('Helvetica', 10)
y = h-120
for k,v in row.items():
    c.drawString(48, y, f'- {k}: {v}')
    y -= 14

c.drawString(40, y-6, 'Prediction Result:')
y -= 24
c.drawString(48, y, f'Default Probability: {prob:.2f}%')

# embed image
if img_bytes:
    try:
        img = ImageReader(io.BytesIO(img_bytes))
        c.drawImage(img, 360, h-220, width=180, height=120, mask='auto')
        print('Embedded PNG into PDF')
    except Exception as e:
        print('Failed embedding PNG:', e)

c.showPage()
c.save()
buf.seek(0)
with open(pdf_path, 'wb') as f:
    f.write(buf.getvalue())

print('Wrote', pdf_path, 'size=', len(open(pdf_path,'rb').read()))
print('Done')
