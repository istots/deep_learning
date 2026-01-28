import os
import sys
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Класи CIFAR-10
CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

def preprocess_image(path):
    """Завантажує і готує зображення до передбачення."""
    img = Image.open(path).convert('RGB')
    img = img.resize((32, 32), Image.BILINEAR)
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict_images(model_path, folder):
    """Передбачає класи для всіх зображень у папці."""
    model = load_model(model_path)

    # Пошук зображень
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    images = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)]

    if not images:
        print("No images found in the folder.")
        return

    for f in images:
        x = preprocess_image(f)
        # Прогноз (імітація рядка прогресу)
        preds = model.predict(x, verbose=0)
        top3_idx = preds[0].argsort()[-3:][::-1]
        print(f"File: {os.path.basename(f)}")
        for idx in top3_idx:
            print(f"  {CLASS_NAMES[idx]}: {preds[0][idx]*100:.2f}%")
        best = top3_idx[0]
        print(f"  -> Predicted class: {CLASS_NAMES[best]}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <model.h5>")
        sys.exit(1)

    model_path = sys.argv[1]
    folder = os.path.dirname(os.path.abspath(__file__))
    predict_images(model_path, folder)
