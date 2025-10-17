import streamlit as st
import joblib
import numpy as np
import os

# ==============================
# 1. Muat Model yang Sudah Disimpan
# ==============================
model_path = os.path.join('models', 'model_harga_mobil.pkl')

try:
    model = joblib.load(model_path)
except FileNotFoundError:
    st.error("❌ File model harga mobil tidak ditemukan. "
             "Pastikan 'model_harga_mobil.pkl' ada di folder 'models'.")
    st.stop()

# ==============================
# 2. Konfigurasi Halaman Streamlit
# ==============================
st.set_page_config(page_title="Prediksi Harga Mobil", layout="centered")

st.header('🚗 Prediksi Harga Mobil Bekas')
st.write("Aplikasi Regresi Linier sederhana untuk memprediksi harga mobil berdasarkan Horsepower.")
st.markdown("---")

# ==============================
# 3. Input Fitur (Horsepower)
# ==============================
st.header("Input Tenaga Mesin (Horsepower)")

hp_input = st.slider(
    label='Horsepower (HP)',
    min_value=50,
    max_value=500,
    value=150,
    step=5,
    help="Masukkan tenaga mesin mobil dalam satuan HP."
)

# ==============================
# 4. Tombol Prediksi
# ==============================
if st.button('Hitung Prediksi Harga Mobil'):
    # Susun input data (model hanya dilatih dengan 1 fitur)
    data_input = np.array([[hp_input]])

    try:
        # Lakukan prediksi
        prediksi_harga_output = model.predict(data_input)[0]

        # Konversi ke harga asli (misal dalam Rupiah)
        harga_asli = prediksi_harga_output * 10000
        harga_asli = max(0, harga_asli)  # Pastikan tidak negatif

        # Format ke bentuk Rupiah (Rp 123.456.789)
        harga_rupiah = "Rp {0:,.0f}".format(harga_asli)
        harga_rupiah = harga_rupiah.replace(",", "#").replace(".", ",").replace("#", ".")

        # ==============================
        # 5. Tampilkan Hasil Prediksi
        # ==============================
        st.markdown("---")
        st.markdown("### 💰 Hasil Prediksi:")
        st.success("Estimasi Harga Mobil:")
        st.metric(label="Nilai Prediksi", value=harga_rupiah)
        st.caption(f"Prediksi didasarkan pada input Horsepower: {hp_input} HP.")

    except Exception as e:
        st.error(f"⚠️ Terjadi kesalahan saat prediksi. Error: {e}")
        st.caption("Pastikan model 'model_harga_mobil.pkl' hanya dilatih dengan satu fitur (Horsepower).")
