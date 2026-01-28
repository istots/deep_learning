import os
import time
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dropout,
                                     Flatten, Dense)
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, EarlyStopping

# ---- Налаштування шляхів ----
DATA_DIR = r"D:\\Lisa\\7sem\\deepl\\lab4\\cifar-10-batches-py"
OUT_DIR = r"."
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Функції для завантаження CIFAR ----
def unpickle(file):
    with open(file, 'rb') as fo:
        d = pickle.load(fo, encoding='bytes')
    return d

def load_cifar10_from_dir(data_dir):
    # Зчитує 5 batch файлів train + test_batch
    X_list = []
    y_list = []
    for i in range(1, 6):
        batch = unpickle(os.path.join(data_dir, f"data_batch_{i}"))
        X_list.append(batch[b'data'])
        y_list += batch[b'labels']
    X_train = np.vstack(X_list).reshape(-1, 3, 32, 32).transpose(0,2,3,1)
    y_train = np.array(y_list)
    test_batch = unpickle(os.path.join(data_dir, "test_batch"))
    X_test = test_batch[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
    y_test = np.array(test_batch[b'labels'])
    return (X_train, y_train), (X_test, y_test)

# ---- Завантаження даних ----
print("Loading CIFAR-10 from:", DATA_DIR)
(X_train, y_train), (X_test, y_test) = load_cifar10_from_dir(DATA_DIR)
print("Train samples:", X_train.shape[0], "Test samples:", X_test.shape[0])

# ---- Параметри ----
batch_size = 32
num_classes = 10
epochs = 25
img_rows, img_cols, img_chan = 32, 32, 3

# ---- Нормалізація і one-hot ----
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
Y_train = to_categorical(y_train, num_classes)
Y_test = to_categorical(y_test, num_classes)

# ---- Модель ----
model = Sequential([
    Conv2D(32, (3,3), padding='same', activation='relu', input_shape=(img_rows,img_cols,img_chan)),
    Conv2D(32, (3,3), padding='same', activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Dropout(0.25),

    Conv2D(64, (3,3), padding='same', activation='relu'),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Dropout(0.25),

    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

# ---- Компайл ----
sgd = SGD(learning_rate=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
model.summary()

# ---- Callbacks: чекпойнт, лог csv, early stop ----
checkpoint_path = os.path.join(OUT_DIR, 'best_model.h5')
csv_log = os.path.join(OUT_DIR, 'training_log.csv')
callbacks = [
    ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1),
    CSVLogger(csv_log),
    EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True, verbose=1)
]

# ---- Навчання + вимір часу ----
start_time = time.time()
history = model.fit(
    X_train, Y_train,
    batch_size=batch_size,
    epochs=epochs,
    validation_split=0.1,
    shuffle=True,
    callbacks=callbacks,
    verbose=2
)
training_time = time.time() - start_time
print(f"Training finished in {training_time:.1f} seconds ({training_time/60:.2f} minutes).")

# ---- Оцінка на тесті ----
test_scores = model.evaluate(X_test, Y_test, verbose=2)
test_acc = test_scores[1]
print(f"Test loss: {test_scores[0]:.4f}  Test accuracy: {test_acc*100:.2f}%")

# ---- Збереження фінальної моделі ----
final_model_path = os.path.join(OUT_DIR, 'final_model.h5')
model.save(final_model_path)
print("Saved final model to:", final_model_path)
print("Best model (by val_accuracy) saved to:", checkpoint_path)
print("Training CSV log:", csv_log)
