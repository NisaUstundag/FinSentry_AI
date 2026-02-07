from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from sklearn.ensemble import IsolationForest
import numpy as np

app = FastAPI(title="FinSentry AI - Autonomous Protection")

# 1. Veri Modeli: Harcama isteği geldiğinde beklediğimiz format
class Transaction(BaseModel):
    amount: float
    hour: int  # 0-23 arası
    location_id: int  # Basitçe lokasyon kodları (örn: 1: Online, 2: Mağaza)

# 2. Sahte Veri Seti (Modelin "Normal"i Öğrenmesi İçin)
# Gerçek bir banka verisi yerine, sistemin alışık olduğu paternleri simüle ediyoruz.
data = {
    'amount': [20, 50, 100, 30, 200, 150, 45, 60, 300, 80],
    'hour': [12, 13, 14, 18, 19, 12, 13, 15, 20, 14],
    'location_id': [2, 2, 1, 2, 1, 2, 2, 2, 1, 2]
}
df_train = pd.DataFrame(data)

# 3. Model Eğitimi (Anomali Tespiti - Isolation Forest)
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(df_train)

@app.get("/")
def home():
    return {"status": "FinSentry AI Aktif", "message": "Görünmez Bankacılık Koruma Katmanı Çalışıyor."}

@app.post("/analyze")
async def analyze_transaction(tx: Transaction):
    # Gelen veriyi modele hazır hale getiriyoruz
    input_data = np.array([[tx.amount, tx.hour, tx.location_id]])
    
    # Tahmin: 1 = Normal, -1 = Anomali (Duygusal Harcama Riski)
    prediction = model.predict(input_data)
    
    if prediction[0] == -1:
        # Sunumda bahsettiğiniz o "Nazik Uyarı/Finansal Mola" tetikleniyor
        return {
            "decision": "RISK_DETECTED",
            "action": "FINANCIAL_PAUSE",
            "message": "Bu harcama alışkanlıklarınızın dışında görünüyor. Onaylamadan önce kısa bir mola vermek ister misiniz?"
        }
    
    return {
        "decision": "SAFE",
        "action": "PROCEED",
        "message": "İşlem güvenli bulundu."
    }