
from pathlib import Path

import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Klasifikasi Customer Churn",
    page_icon="",
    layout="centered"
)

# MELATIH MODEL LANGSUNG DARI CSV
@st.cache_resource
def load_model():
    file_path = Path(__file__).resolve().parent / "Telco-Customer-Churn.csv"
    df = pd.read_csv(file_path)

    features = [
        "tenure",
        "Contract",
        "InternetService",
        "MonthlyCharges",
        "TechSupport"
    ]

    df = df.dropna(subset=features + ["Churn"]).copy()

    X = df[features]
    y = df["Churn"].map({"No": 0, "Yes": 1})

    numeric_features = ["tenure", "MonthlyCharges"]
    categorical_features = [
        "Contract",
        "InternetService",
        "TechSupport"
    ]

    preprocessing = ColumnTransformer([
        ("numeric", "passthrough", numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X, y)
    return model


# DESAIN
st.markdown("""
<style>
.stApp {background-color: #f5f9ff;}
.block-container {max-width: 850px; padding-top: 2rem;}
h1 {color: #183b63; font-weight: 750;}
h2, h3 {color: #244d75;}
div[data-testid="stForm"] {
    background-color: #ffffff;
    border: 1px solid #d5e5f3;
    border-radius: 12px;
    padding: 20px;
}
div.stFormSubmitButton > button {
    background-color: #397fa8;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}
div.stFormSubmitButton > button:hover {
    background-color: #245e85;
    color: white;
}
div[data-testid="stAlert"] {border-radius: 9px;}
.footer {
    text-align: center;
    color: #8299ae;
    font-size: 12px;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)


# JUDUL DAN STIKER
col1, col2 = st.columns([5, 1])

with col1:
    st.title("Klasifikasi Customer Churn")
    st.write(
        "Aplikasi untuk mengklasifikasikan pelanggan "
        "telekomunikasi yang berpotensi berhenti berlangganan."
    )

with col2:
    st.markdown("""
    <div style="padding-top:12px;">
    <svg width="115" height="110" viewBox="0 0 150 140"
         xmlns="http://www.w3.org/2000/svg">
      <circle cx="76" cy="68" r="60" fill="#e4f1fb"/>
      <rect x="42" y="17" width="67" height="100"
            rx="12" fill="#244d75"/>
      <rect x="48" y="25" width="55" height="83"
            rx="6" fill="#ffffff"/>
      <rect x="57" y="77" width="8" height="21"
            rx="2" fill="#91c4e5"/>
      <rect x="70" y="62" width="8" height="36"
            rx="2" fill="#579bc4"/>
      <rect x="83" y="45" width="8" height="53"
            rx="2" fill="#398b91"/>
      <circle cx="119" cy="35" r="19" fill="#cceee8"/>
      <path d="M110 35 L117 42 L129 27"
            fill="none" stroke="#268b79"
            stroke-width="4" stroke-linecap="round"
            stroke-linejoin="round"/>
      <circle cx="26" cy="91" r="16" fill="#d2e8f8"/>
      <circle cx="26" cy="86" r="5" fill="#397fa8"/>
      <path d="M15 105 Q26 91 37 105" fill="#397fa8"/>
      <path d="M8 119 L27 119" stroke="#579bc4"
            stroke-width="4" stroke-linecap="round"/>
    </svg>
    </div>
    """, unsafe_allow_html=True)


# FORM DATA PELANGGAN
st.subheader("Data Pelanggan")
st.write("Masukkan informasi pelanggan berikut untuk melakukan prediksi.")

with st.form("form_prediksi"):
    tenure = st.number_input(
        "Lama Berlangganan (Bulan)",
        min_value=0, max_value=100, value=12
    )

    contract = st.selectbox(
        "Jenis Kontrak",
        ["Month-to-month", "One year", "Two year"]
    )

    internet = st.selectbox(
        "Jenis Layanan Internet",
        ["DSL", "Fiber optic", "No"]
    )

    monthly_charges = st.number_input(
        "Biaya Bulanan ($)",
        min_value=0.0, value=70.0, step=1.0
    )

    tech_support = st.selectbox(
        "Layanan Bantuan Teknis",
        ["Yes", "No", "No internet service"]
    )

    submit = st.form_submit_button("Prediksi Customer Churn")


# HASIL PREDIKSI
if submit:
    try:
        with st.spinner("Sedang memproses prediksi..."):
            model = load_model()

            data = pd.DataFrame([{
                "tenure": tenure,
                "Contract": contract,
                "InternetService": internet,
                "MonthlyCharges": monthly_charges,
                "TechSupport": tech_support
            }])

            hasil = int(model.predict(data)[0])
            probabilitas = float(model.predict_proba(data)[0][1]) * 100

        st.subheader("Hasil Klasifikasi")

        if hasil == 1:
            st.error("Churn (Berhenti Berlangganan)")
        else:
            st.success("Tidak Churn (Tetap Berlangganan)")

        st.write("**Kode:**", hasil)
        st.write(f"**Probabilitas Churn:** {probabilitas:.2f}%")

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")


# FOOTER
st.markdown("""
<div class="footer">
    Klasifikasi Customer Churn | Random Forest
</div>
""", unsafe_allow_html=True)
