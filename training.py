import os
import numpy as np
import tensorflow as tf
# Hapus: dotenv, kagglehub (Tidak diperlukan untuk data lokal)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# --- Configuration ---
MODEL_FILENAME = 'best_sorter_V4_Local.h5' # Nama model baru untuk data lokal
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
# --- PATH LOKAL BARU ---
# Ganti dengan nama folder root data Anda di direktori proyek
LOCAL_DATA_DIR = 'dataset/Training Data'
# -----------------------


# --- Model Training ---
def train_model():
    """
    Loads data generators, builds the MobileNetV2 model, and trains it 
    using the locally defined folder structure.
    """
    
    # === Penentuan Path Data (Sederhana) ===
    # Keras langsung menunjuk ke folder lokal Anda
    final_data_dir = os.path.join(os.getcwd(), LOCAL_DATA_DIR)
    print(f"Menggunakan folder data utama (LOKAL): {final_data_dir}")

    # Cek akhir: pastikan folder ada
    if not os.path.isdir(final_data_dir):
         raise FileNotFoundError(f"❌ ERROR: Folder data lokal TIDAK DITEMUKAN: {final_data_dir}\nPastikan folder '{LOCAL_DATA_DIR}' sudah dibuat dan berisi subfolder kelas.")
    # ==================================

    # 1. Data Augmentation and Preprocessing (Data Generators)
    print("Setting up Data Generators with aggressive augmentation...")
    
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        validation_split=0.1,    
        # AUGMENTASI AGRESIIF (Untuk simulasi kondisi real-time):
        rotation_range=40,        
        width_shift_range=0.3,    
        height_shift_range=0.3,    
        shear_range=0.3,          
        zoom_range=0.3,           
        horizontal_flip=True,
        brightness_range=[0.5, 1.5]
    )

    # Load data from directories
    train_generator = train_datagen.flow_from_directory(
        final_data_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        final_data_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    
    num_classes = train_generator.num_classes
    print(f"Found {num_classes} classes.")

    # 2. Build the MobileNetV2 Model (Transfer Learning)
    print("Building MobileNetV2 model architecture...")
    
    base_model = MobileNetV2(
        input_shape=IMAGE_SIZE + (3,),
        include_top=False,
        weights='imagenet'
    )
    
    base_model.trainable = False
    
    # Buat Model Transfer Learning
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    

    # 3. Compile the Model
    model.compile(
        loss='categorical_crossentropy',
        optimizer=Adam(learning_rate=0.0001), 
        metrics=['accuracy']
    )

    # 4. Train the Model 
    print("Starting Model Training with MobileNetV2 and Aggressive Augmentation...")
    
    # EarlyStopping
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ]
    
    # Training
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        callbacks=callbacks
    )

    # 5. Save the Model
    model.save(MODEL_FILENAME)
    print(f"\n✅ Training complete. Model saved as: {MODEL_FILENAME}")
    
    return list(train_generator.class_indices.keys())

# --- Main Execution ---
if __name__ == "__main__":
    # Panggil train_model() tanpa parameter path
    class_names = train_model()
    
    # Simpan nama kelas untuk digunakan di app.py
    if class_names:
        print("\n--- Model Training Summary ---")
        print(f"Trained Model Filename: {MODEL_FILENAME}")
        print(f"Classes found: {class_names}")