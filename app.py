import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="Credit Card Fraud Detection (ANN)",
    page_icon="💳",
    layout="wide"
)

# =========================
# LOAD MODEL & SCALER
# =========================
model = load_model("model_ann.h5")
scaler = joblib.load("scaler.pkl")

# =========================
# HEADER
# =========================
st.title("💳 Credit Card Fraud Detection")
st.subheader("Artificial Neural Network (ANN)")
st.write("""
Aplikasi ini digunakan untuk **memprediksi apakah suatu transaksi kartu kredit 
termasuk FRAUD (penipuan) atau NORMAL**, berdasarkan model 
**Artificial Neural Network (ANN)** yang telah dilatih.
""")

st.markdown("---")

# =========================
# SIDEBAR – INPUT DATA
# =========================
st.sidebar.header("🔢 Input Data Transaksi")

amount = st.sidebar.number_input(
    "Nominal Transaksi (Amount)",
    min_value=0.0,
    max_value=100000.0,
    value=150.0,
    help="Jumlah uang dalam transaksi kartu kredit"
)

v1 = st.sidebar.number_input("V1", -30.0, 30.0, 0.0)
v2 = st.sidebar.number_input("V2", -30.0, 30.0, 0.0)
v3 = st.sidebar.number_input("V3", -30.0, 30.0, 0.0)
v4 = st.sidebar.number_input("V4", -30.0, 30.0, 0.0)
v5 = st.sidebar.number_input("V5", -30.0, 30.0, 0.0)
v6 = st.sidebar.number_input("V6", -30.0, 30.0, 0.0)
v7 = st.sidebar.number_input("V7", -30.0, 30.0, 0.0)
v8 = st.sidebar.number_input("V8", -30.0, 30.0, 0.0)

# =========================
# MAIN AREA
# =========================
col1, col2 = st.columns(2)

# =========================
# PREDIKSI
# =========================
if st.sidebar.button("🔍 Prediksi Transaksi"):
    input_data = np.array([[amount, v1, v2, v3, v4, v5, v6, v7, v8]])
    input_scaled = scaler.transform(input_data)

    prob = model.predict(input_scaled)[0][0]

    col1.subheader("📊 Hasil Prediksi")

    col1.metric(
        label="Probabilitas Fraud",
        value=f"{prob:.4f}"
    )

    if prob > 0.5:
        col1.error("⚠️ Transaksi TERDETEKSI FRAUD")
        keputusan = "Fraud"
    else:
        col1.success("✅ Transaksi TERDETEKSI NORMAL")
        keputusan = "Normal"

    # =========================
    # VISUALISASI PROBABILITAS
    # =========================
    col2.subheader("📈 Visualisasi Probabilitas")

    fig, ax = plt.subplots()
    ax.bar(["Normal", "Fraud"], [1 - prob, prob])
    ax.set_ylabel("Probabilitas")
    ax.set_title("Distribusi Probabilitas Prediksi")
    col2.pyplot(fig)

    # =========================
    # PENJELASAN HASIL
    # =========================
    st.markdown("---")
    st.subheader("🧠 Interpretasi Hasil")

    st.write(f"""
    Berdasarkan hasil prediksi model ANN:

    - **Probabilitas Fraud**: `{prob:.4f}`
    - **Keputusan Model**: **{keputusan}**

    Jika nilai probabilitas **lebih dari 0.5**, maka transaksi diklasifikasikan sebagai **Fraud**.
    Sebaliknya, jika **kurang dari atau sama dengan 0.5**, transaksi dianggap **Normal**.
    """)

    st.info("""
    ⚠️ **Catatan Penting**  
    Dalam sistem deteksi fraud, model cenderung dibuat lebih sensitif 
    untuk menghindari *false negative* (fraud yang tidak terdeteksi).
    """)

# =========================
# PENJELASAN FITUR (USER GUIDE)
# =========================
st.markdown("---")
st.subheader("📘 Panduan Pengisian Data Input")

st.write("""
Dataset yang digunakan merupakan dataset **Credit Card Fraud 2023**.  
Fitur **V1–V8** adalah hasil transformasi (PCA) dari data transaksi asli, 
sehingga **tidak merepresentasikan nilai langsung**, tetapi pola matematis tertentu.
""")

data_penjelasan = pd.DataFrame({
    "Fitur": ["Amount", "V1 – V8"],
    "Penjelasan": [
        "Jumlah nominal transaksi kartu kredit.",
        "Fitur hasil transformasi PCA yang merepresentasikan pola perilaku transaksi."
    ]
})

st.table(data_penjelasan)

st.markdown("""
### Contoh Input Data
| Fitur | Contoh Nilai | Keterangan |
|-----|------------|-----------|
| Amount | 150 | Transaksi belanja normal |
| V1–V8 | Nilai kecil (sekitar -2 sampai 2) | Umumnya transaksi normal |
| V1–V8 | Nilai ekstrem | Bisa mengindikasikan pola anomali |
""")

st.success("""
🎯 **Tips Penggunaan**
- Coba nilai **Amount besar** dengan nilai V ekstrem untuk melihat prediksi fraud.
- Gunakan nilai kecil & stabil untuk simulasi transaksi normal.
""")

# =========================
# FOOTER
# =========================
st.markdown("---")
st.caption("Aplikasi ini dikembangkan sebagai bagian dari Tugas Akhir 11 – Implementasi ANN")
