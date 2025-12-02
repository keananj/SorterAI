import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io

# ==========================================
# KONFIGURASI
# ==========================================
# Mengatur Flask untuk mencari template di direktori saat ini
app = Flask(__name__, template_folder='.') 
CORS(app) 

# --- MODEL BARU (V4_Local) ---
MODEL_FILENAME = 'best_sorter_V4_Local.h5' 
IMAGE_SIZE = (224, 224) 
model = None 

# Daftar Kelas (HARUS SESUAI DENGAN SUBFOLDER DI DATASET LOKAL ANDA)
# Berdasarkan folder: cardboard, glass, metal, paper, plastic, trash
CLASS_NAMES = [
    'cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'
]

# ==========================================
# FUNGSI PEMUATAN MODEL
# ==========================================
def load_ai_model():
    """Memuat model yang sudah dilatih saat server dimulai."""
    global model
    print(f"Memuat model: {MODEL_FILENAME}...")
    try:
        if not os.path.exists(MODEL_FILENAME):
            print(f"❌ ERROR: File model '{MODEL_FILENAME}' tidak ditemukan. Apakah pelatihan sudah selesai?")
            return
            
        model = load_model(MODEL_FILENAME)
        # Menjalankan prediksi dummy untuk pemanasan model
        dummy_input = np.zeros((1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)
        model.predict(dummy_input) 
        print("✅ Model berhasil dimuat!")

    except Exception as e:
        print(f"❌ Kesalahan Kritis saat memuat model: {e}")

# ==========================================
# RUTE FLASK
# ==========================================

@app.route('/')
def index():
    """Menyajikan halaman HTML utama."""
    # Flask akan otomatis mencari index.html di direktori root.
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint API untuk menerima gambar dan mengembalikan klasifikasi."""
    
    if model is None:
        return jsonify({'error': 'Model tidak dimuat. Silakan periksa log server.'}), 503

    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah'}), 400
        
    file = request.files['file']
    
    try:
        # 1. Buka Stream Gambar
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        
        # 2. Resize dan Pra-proses
        img = img.resize(IMAGE_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        # PENTING: Normalisasi untuk MobileNetV2
        # MobileNetV2 menggunakan fungsi preprocessing sendiri yang sudah ada di training.py,
        # tetapi untuk deployment, seringkali cukup dengan membagi 255.0 atau menggunakan fungsi aslinya.
        # Kita akan menggunakan pembagian 255.0 karena itu adalah praktik yang paling aman di luar generator.
        img_array /= 255.0 

        # 3. Prediksi
        predictions = model.predict(img_array)
        
        # Mengambil hasil
        predicted_index = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]) * 100)
        
        result_class = CLASS_NAMES[predicted_index]
        
        # 4. Mengirim hasil
        return jsonify({
            'class': result_class,
            'confidence': f"{confidence:.2f}"
        })

    except Exception as e:
        print(f"Kesalahan Prediksi: {e}")
        return jsonify({'error': f'Kesalahan saat memproses gambar: {e}'}), 500


if __name__ == '__main__':
    load_ai_model() 
    app.run(debug=True, port=5000)