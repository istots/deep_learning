import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.decomposition import PCA
import pickle
import os
import warnings

warnings.filterwarnings('ignore') 

# ---------- Налаштування ----------
# !!! Вкажіть шлях до файлу NSL-KDD, що містить деталізовані мітки, наприклад KDDTest+.txt !!!
DATA_PATH = "D:\\Lisa\\7sem\\deepl\\nsl-kdd\\KDDTest+.txt" 
SAVE_MODEL = "pnn_nsl_kdd_phf_weighted.pkl" 
TEST_SIZE = 0.25
RANDOM_STATE = 42
SIGMA = 0.01 # Зберігаємо мінімальне значення Sigma
USE_PCA = True
PCA_COMPONENTS = 30 
CHUNK_SIZE = 500  
# Зменшимо Undersampling Normal
MAX_NORMAL_SAMPLES = 20000 

# ---------- АДАПТОВАНИЙ МЕТОД ЗАВАНТАЖЕННЯ ДЛЯ NSL-KDD (З ВИДІЛЕННЯМ PHF) ----------
def load_nsl_kdd_phf(path):
    """Завантажує NSL-KDD і створює бінарну мітку: 1 - phf, 0 - інше."""
    print("Loading data from:", path)
    
    # 41 ознака + мітка + score
    COL_NAMES = [f"f{i}" for i in range(1, 42)] + ["label", "score"]
    df = pd.read_csv(path, header=None, names=COL_NAMES, index_col=False, low_memory=False)
    
    # Створюємо бінарну мітку: 1 - phf, 0 - все інше (normal та інші атаки)
    labels_binary = (df['label'] == 'phf').astype(int)
    
    return df.drop(columns=['label', 'score']), labels_binary

def preprocess(X_df, fit_transformers=True, transformers=None):
    """Кодування категоріальних змінних і нормалізація."""
    
    # Категоріальні стовпці: f2=protocol_type, f3=service, f4=flag
    cat_cols = ['f2', 'f3', 'f4'] 
    numeric_cols = [c for c in X_df.columns if c not in cat_cols]

    X_df[numeric_cols] = X_df[numeric_cols].fillna(0)

    if fit_transformers:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        cat_part = ohe.fit_transform(X_df[cat_cols])
        scaler = StandardScaler()
    else:
        ohe = transformers['ohe']
        scaler = transformers['scaler']
        cat_part = ohe.transform(X_df[cat_cols])

    num_part = X_df[numeric_cols].astype(float).to_numpy()
    X = np.hstack([num_part, cat_part])

    if fit_transformers:
        X = scaler.fit_transform(X)
        return X, {'ohe': ohe, 'scaler': scaler, 'numeric_cols': numeric_cols, 'cat_cols': cat_cols}
    else:
        X = scaler.transform(X)
        return X, transformers

# ---------- PNN реалізація зі зважуванням класів (без змін) ----------
class PNN:
    def __init__(self, sigma=1.0):
        self.sigma = sigma
        self.X_train = None
        self.y_train = None
        self.classes_ = None
        self.class_indices = {}  
        self.class_weights = {}  

    def fit(self, X, y):
        self.X_train = np.asarray(X)
        self.y_train = np.asarray(y)
        self.classes_, counts = np.unique(self.y_train, return_counts=True)
        n_samples = len(self.y_train)
        
        n_classes = len(self.classes_)
        for c, count in zip(self.classes_, counts):
            self.class_indices[c] = np.where(self.y_train == c)[0]
            self.class_weights[c] = n_samples / (n_classes * count) 
        
        print("PNN fitted: classes:", self.classes_, "counts:", dict(zip(self.classes_, counts)))
        print("Class Weights:", {c: f"{w:.4f}" for c, w in self.class_weights.items()})


    def _score_chunk(self, X_chunk):
        m = X_chunk.shape[0]
        scores = np.zeros((m, len(self.classes_)))
        two_sigma2 = 2.0 * (self.sigma ** 2)
        
        for idx, c in enumerate(self.classes_):
            idxs = self.class_indices[c]
            XC = self.X_train[idxs]  
            
            a2 = np.sum(X_chunk**2, axis=1, keepdims=True)
            b2 = np.sum(XC**2, axis=1)
            ab = X_chunk.dot(XC.T)
            dist2 = a2 + b2 - 2*ab
            
            K = np.exp(-dist2 / two_sigma2)
            
            sum_K = np.sum(K, axis=1)
            scores[:, idx] = sum_K * self.class_weights[c]

        return scores

    def predict(self, X, chunk_size=1000):
        X = np.asarray(X)
        m = X.shape[0]
        preds = np.zeros(m, dtype=self.classes_.dtype)
        for start in range(0, m, chunk_size):
            end = min(start + chunk_size, m)
            Xchunk = X[start:end]
            scores = self._score_chunk(Xchunk)  
            choices = np.argmax(scores, axis=1)
            preds[start:end] = self.classes_[choices]
        return preds

    def predict_proba(self, X, chunk_size=1000):
        X = np.asarray(X)
        m = X.shape[0]
        probs = np.zeros((m, len(self.classes_)))
        for start in range(0, m, chunk_size):
            end = min(start + chunk_size, m)
            Xchunk = X[start:end]
            scores = self._score_chunk(Xchunk)
            ssum = np.sum(scores, axis=1, keepdims=True)
            ssum[ssum == 0] = 1e-12
            probs[start:end] = scores / ssum
        return probs

# ---------- Основний експеримент (Адаптація до NSL-KDD PHF) ----------
def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}. Вкажіть правильний шлях до файлу NSL-KDD Test Set.")

    # --- Завантаження даних (НОВИЙ МЕТОД: PHF) ---
    df_X_all, labels_binary = load_nsl_kdd_phf(DATA_PATH)
    
    # --- Undersampling "non-phf" (клас 0) ---
    non_phf_idx = labels_binary[labels_binary == 0].index
    phf_idx = labels_binary[labels_binary == 1].index

    # Обмеження "non-phf" до MAX_NORMAL_SAMPLES
    if len(non_phf_idx) > MAX_NORMAL_SAMPLES:
         non_phf_idx = non_phf_idx.to_series().sample(MAX_NORMAL_SAMPLES, random_state=RANDOM_STATE).index

    sel_idx = phf_idx.union(non_phf_idx)
    df_X_all = df_X_all.loc[sel_idx]
    labels_binary = labels_binary.loc[sel_idx]
    
    num_phf = labels_binary.sum()
    num_non_phf = len(df_X_all) - num_phf

    print(f"Після початкового Undersampling: всього {len(df_X_all)} записів "
          f"(phf={num_phf}, non-phf={num_non_phf})")

    # --- Попередня обробка ВСІХ даних ---
    X_all_processed, trans = preprocess(df_X_all, fit_transformers=True)
    
    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_all_processed, labels_binary.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels_binary.to_numpy()
    )

    print("Train/test sizes:", 
          X_train.shape[0], X_test.shape[0], 
          "Positive phf in train:", y_train.sum(),
          "in test:", y_test.sum())
    
    # --- PCA ---
    if USE_PCA:
        print(f"Applying PCA -> {PCA_COMPONENTS} components")
        pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)
    else:
        pca = None

    # --- Навчання PNN ---
    pnn = PNN(sigma=SIGMA)
    t0 = time.time()
    pnn.fit(X_train, y_train) 
    train_time = time.time() - t0
    print(f"Training завершено за {train_time:.2f} с")

    # --- Прогноз ---
    t0 = time.time()
    y_pred = pnn.predict(X_test, chunk_size=CHUNK_SIZE)
    predict_time = time.time() - t0
    print(f"Prediction on test set done in {predict_time:.2f} с")

    # --- Метрики ---
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Results ===")
    print("Accuracy:", acc)
    print("Precision (phf):", prec)
    print("Recall (phf):", rec)
    print("F1 (phf):", f1)
    print("Confusion matrix (rows=true, cols=pred):\n", cm)

    # Збереження моделі
    model_bundle = {
        'pnn': pnn,
        'trans': trans,
        'pca': pca,
        'params': {'SIGMA': SIGMA, 'USE_PCA': USE_PCA, 'PCA_COMPONENTS': PCA_COMPONENTS}
    }
    with open(SAVE_MODEL, 'wb') as f:
        pickle.dump(model_bundle, f)
    print("Model saved to", SAVE_MODEL)

    return {
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        'train_time_s': train_time, 'predict_time_s': predict_time, 'confusion_matrix': cm
    }

if __name__ == "__main__":
    results = main()