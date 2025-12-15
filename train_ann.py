import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# =========================
# 1. LOAD DATA & EDA SINGKAT
# =========================
df = pd.read_csv("creditcard_2023.csv")

print("Jumlah data:", df.shape)
print("\nDistribusi kelas:")
print(df['Class'].value_counts())

# =========================
# 2. PREPROCESSING
# =========================
features = [
    'Amount',
    'V1', 'V2', 'V3', 'V4',
    'V5', 'V6', 'V7', 'V8'
]

X = df[features]
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

print("\nPreprocessing selesai")

# =========================
# 3. DEFINISI MODEL ANN
# =========================
model = Sequential([
    Dense(16, activation='relu', input_shape=(9,)),
    Dropout(0.5),
    Dense(8, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nRingkasan Arsitektur Model:")
model.summary()

# =========================
# 4. TRAINING PROCESS
# =========================
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# =========================
# 5. VISUALISASI LOSS & ACCURACY
# =========================
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

plt.figure()
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# =========================
# 6. ANALISIS OVERFITTING (OUTPUT TEKS)
# =========================
print("\n===== ANALISIS LEARNING CURVE =====")

final_train_loss = history.history['loss'][-1]
final_val_loss = history.history['val_loss'][-1]

print(f"Training Loss akhir     : {final_train_loss:.4f}")
print(f"Validation Loss akhir   : {final_val_loss:.4f}")

if final_val_loss > final_train_loss:
    print("Kesimpulan: TERDAPAT INDIKASI OVERFITTING")
    print("Validation loss lebih tinggi saat training loss terus menurun.")
else:
    print("Kesimpulan: TIDAK TERDAPAT OVERFITTING SIGNIFIKAN")
    print("Training dan validation loss relatif seimbang.")

# =========================
# 7. EVALUASI AKHIR (TEST SET)
# =========================
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# =========================
# 8. SIMPAN MODEL
# =========================
model.save("model_ann.h5")
print("\nModel berhasil disimpan sebagai model_ann.h5")
