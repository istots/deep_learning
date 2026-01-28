import os
import pickle
import sys
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import random

# ---- Функція для завантаження CIFAR ----
def unpickle(file):
    with open(file, 'rb') as fo:
        d = pickle.load(fo, encoding='bytes')
    return d

def load_cifar10_from_dir(data_dir):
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

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

def predict_cifar_samples(model_path, data_dir, num_samples=5):
    """
    Завантажує модель та робить передбачення для випадкових
    зображень із тестового набору CIFAR-10.
    """
    print("Loading model from:", model_path)
    try:
        model = load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print("Loading CIFAR-10 test data from:", data_dir)
    _, (X_test, y_test) = load_cifar10_from_dir(data_dir)

    X_test = X_test.astype("float32") / 255.0

    total_test_samples = X_test.shape[0]
    indices = random.sample(range(total_test_samples), min(num_samples, total_test_samples))
    
    print(f"\nMaking predictions for {len(indices)} random samples from X_test:")
    
    for i in indices:
        # Вибір одного зображення та його мітки
        sample_img = X_test[i]
        true_label_idx = y_test[i]
        true_label_name = CLASS_NAMES[true_label_idx]
        
        # Додавання виміру батчу (1, 32, 32, 3)
        x = np.expand_dims(sample_img, axis=0) 
        
        # Прогноз
        preds = model.predict(x, verbose=0)
        top3_idx = preds[0].argsort()[-3:][::-1]
        
        # Виведення результатів
        print(f"\nSample Index: {i}, True Class: **{true_label_name}**")
        print("Top 3 Predictions:")
        for idx in top3_idx:
            print(f"  {CLASS_NAMES[idx]}: {preds[0][idx]*100:.2f}%")
        
        best = top3_idx[0]
        predicted_class_name = CLASS_NAMES[best]
        match_status = "✅ CORRECT" if best == true_label_idx else "❌ INCORRECT"
        print(f"  -> Predicted class: **{predicted_class_name}** ({match_status})")

if __name__ == "__main__":
    OUT_DIR = r"."
    MODEL_PATH = os.path.join(OUT_DIR, 'best_model.h5')
    DATA_DIR_CIFAR = r"D:\\Lisa\\7sem\\deepl\\lab4\\cifar-10-batches-py"
    
    predict_cifar_samples(MODEL_PATH, DATA_DIR_CIFAR, num_samples=10)

