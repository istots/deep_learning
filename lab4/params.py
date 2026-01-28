import numpy as np
import pickle
import os
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import seaborn as sns

# --- Налаштування шляхів ---
# Увага: Ці шляхи мають бути коректними на вашій системі!
OUT_DIR = r"." # Припускаємо, що модель 'best_model.h5' знаходиться тут
DATA_DIR_CIFAR = r"D:\\Lisa\\7sem\\deepl\\lab4\\cifar-10-batches-py" # Ваш шлях до даних CIFAR-10
MODEL_PATH = os.path.join(OUT_DIR, 'best_model.h5')

# Класи CIFAR-10
CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# ---- Функції для завантаження CIFAR (ВІДНОВЛЕНО З ВАШОГО ОРИГІНАЛЬНОГО КОДУ) ----
def unpickle(file):
    with open(file, 'rb') as fo:
        d = pickle.load(fo, encoding='bytes')
    return d

def load_cifar10_from_dir(data_dir):
    # Зчитує 5 batch файлів train + test_batch
    X_list = []
    y_list = []
    # Завантаження тренувальних даних (потрібно для того, щоб функція коректно працювала, хоча ми використовуємо лише тестові)
    for i in range(1, 6):
        batch = unpickle(os.path.join(data_dir, f"data_batch_{i}"))
        X_list.append(batch[b'data'])
        y_list += batch[b'labels']
    X_train = np.vstack(X_list).reshape(-1, 3, 32, 32).transpose(0,2,3,1)
    y_train = np.array(y_list)
    
    # Завантаження тестових даних
    test_batch = unpickle(os.path.join(data_dir, "test_batch"))
    X_test = test_batch[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
    y_test = np.array(test_batch[b'labels'])
    
    return (X_train, y_train), (X_test, y_test)

# ---- Функція детальної оцінки ----
def detailed_evaluation(model, X_test, y_test, class_names):
    """
    Виконує передбачення та виводить детальні метрики ефективності:
    Матрицю плутанини та Звіт про класифікацію.
    """
    print("\n--- Детальна оцінка ефективності ---")
    
    # 1. Передбачення класів
    # Модель повертає ймовірності (one-hot), перетворюємо їх на індекси класів
    Y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(Y_pred, axis=1) # Індекс з максимальною ймовірністю
    
    # 2. Матриця плутанини (Confusion Matrix)
    # Показує, які класи з якими плутає модель
    print("\nМатриця плутанини (Confusion Matrix):")
    conf_mx = confusion_matrix(y_test, y_pred_classes)
    print(conf_mx)

    # 2. Матриця плутанини (Confusion Matrix)
    # Показує, які класи з якими плутає модель
    print("\nМатриця плутанини (Confusion Matrix):")
    conf_mx = confusion_matrix(y_test, y_pred_classes)
    print(conf_mx)

    # --- Візуалізація Матриці Плутанини ---
    plt.figure(figsize=(10, 8)) # Розмір графіку
    sns.heatmap(
        conf_mx,
        annot=True,      # Показувати значення в клітинках
        fmt="d",         # Формат чисел (цілі числа)
        cmap="Blues",    # Колірна схема (можна спробувати "YlGnBu", "viridis" тощо)
        xticklabels=class_names, # Мітки по осі X (передбачені класи)
        yticklabels=class_names  # Мітки по осі Y (справжні класи)
    )
    plt.xlabel('Передбачені класи')
    plt.ylabel('Справжні класи')
    plt.title('Матриця плутанини для CIFAR-10')
    plt.xticks(rotation=45, ha='right') # Повернути мітки X для кращої читабельності
    plt.yticks(rotation=0) # Мітки Y залишаємо горизонтально
    plt.tight_layout() # Автоматично налаштувати параметри підграфіка для щільних макетів
    plt.show() # Показати графік
    
    # 3. Звіт про класифікацію
    # Включає Precision, Recall та F1-Score для кожного класу
    print("\nЗвіт про класифікацію (Classification Report):")
    report = classification_report(y_test, y_pred_classes, target_names=class_names, digits=4)
    print(report)

# --- Блок виконання ---
if __name__ == "__main__":
    print(f"Loading data from: {DATA_DIR_CIFAR}")
    print(f"Loading model from: {MODEL_PATH}")
    
    try:
        # Завантажуємо дані
        _, (X_test, y_test) = load_cifar10_from_dir(DATA_DIR_CIFAR) 
        # Нормалізація
        X_test = X_test.astype("float32") / 255.0
        
        print(f"Test samples loaded: {X_test.shape[0]}")
        
        # Завантажуємо модель
        model = load_model(MODEL_PATH)
        
        # Виконуємо детальну оцінку
        detailed_evaluation(model, X_test, y_test, CLASS_NAMES)
        
    except FileNotFoundError as e:
        print(f"\nFATAL ERROR: One of the required files/directories was not found: {e}")
        print("Please check if DATA_DIR_CIFAR and MODEL_PATH are set correctly.")
    except Exception as e:
        print(f"\nAn error occurred during evaluation: {e}")