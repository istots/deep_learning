import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE
import pickle
import os
import warnings

warnings.filterwarnings('ignore')

#налаштування
DATA_PATH = "D:\\Lisa\\7sem\\deepl\\kddcup.data.corrected"
SAVE_MODEL = "pnn_phf_model_smote.pkl"
TEST_SIZE = 0.25
RANDOM_STATE = 42
SIGMA = 0.01
USE_PCA = True
PCA_COMPONENTS = 30
CHUNK_SIZE = 500
MAX_NORMAL_SAMPLES = 50000

#завантаження
def load_kdd(path):
    print("Loading data from:", path)
    col_count = 42
    cols = [f"f{i}" for i in range(col_count - 1)] + ["label"]
    df = pd.read_csv(path, header=None, names=cols, index_col=False, low_memory=False)
    df['label'] = df['label'].astype(str).str.strip().str.replace('.', '', regex=False)
    return df.drop(columns=['label']), df['label']

#препроцесінг
def preprocess(X_df, fit_transformers=True, transformers=None):
    cat_cols = ['f1', 'f2', 'f3']
    numeric_cols = [c for c in X_df.columns if c not in cat_cols]
    X_df[numeric_cols] = X_df[numeric_cols].fillna(0)

    if fit_transformers:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        cat_part = ohe.fit_transform(X_df[cat_cols])
        scaler = StandardScaler()
        num_part = scaler.fit_transform(X_df[numeric_cols])
    else:
        ohe = transformers['ohe']
        scaler = transformers['scaler']
        cat_part = ohe.transform(X_df[cat_cols])
        num_part = scaler.transform(X_df[numeric_cols])

    X = np.hstack([num_part, cat_part])
    if fit_transformers:
        return X, {'ohe': ohe, 'scaler': scaler, 'numeric_cols': numeric_cols, 'cat_cols': cat_cols}
    else:
        return X, transformers

#pnn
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
        print("PNN fitted:", dict(zip(self.classes_, counts)))

    def _score_chunk(self, X_chunk):
        m = X_chunk.shape[0]
        scores = np.zeros((m, len(self.classes_)))
        two_sigma2 = 2.0 * (self.sigma ** 2)
        for idx, c in enumerate(self.classes_):
            XC = self.X_train[self.class_indices[c]]
            a2 = np.sum(X_chunk**2, axis=1, keepdims=True)
            b2 = np.sum(XC**2, axis=1)
            ab = X_chunk.dot(XC.T)
            dist2 = a2 + b2 - 2 * ab
            K = np.exp(-dist2 / two_sigma2)
            scores[:, idx] = np.sum(K, axis=1) * self.class_weights[c]
        return scores

    def predict(self, X, chunk_size=1000):
        X = np.asarray(X)
        m = X.shape[0]
        preds = np.zeros(m, dtype=self.classes_.dtype)
        for start in range(0, m, chunk_size):
            end = min(start + chunk_size, m)
            scores = self._score_chunk(X[start:end])
            preds[start:end] = self.classes_[np.argmax(scores, axis=1)]
        return preds

def main():
    total_start = time.time()

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    load_start = time.time()
    df_X_all, labels_all = load_kdd(DATA_PATH)
    labels_binary = (labels_all == 'phf').astype(int)
    load_time = time.time() - load_start

    #ub=ndersampling (оскільки час викоання для повного набору буде занадто великим)
    df_X_all['label'] = labels_binary
    df_phf = df_X_all[df_X_all['label'] == 1]
    df_normal = df_X_all[df_X_all['label'] == 0]
    df_normal_down = resample(df_normal, replace=False, n_samples=MAX_NORMAL_SAMPLES, random_state=RANDOM_STATE)
    df_combined = pd.concat([df_phf, df_normal_down]).sample(frac=1, random_state=RANDOM_STATE)
    y_combined = df_combined['label']
    X_combined = df_combined.drop(columns=['label'])

    X_temp, _ = preprocess(X_combined, fit_transformers=True)

    #розбивка на тест/трейн
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_temp, y_combined.values, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_combined.values
    )

    print(f"After split: Train={X_train_raw.shape[0]}, Test={X_test_raw.shape[0]}, phf in train={y_train_raw.sum()}, phf in test={y_test_raw.sum()}")

    n_minority = int(np.sum(y_train_raw == 1))
    k = min(3, max(1, n_minority - 1))
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_raw, y_train_raw)
    print(f"Після SMOTE on train: {X_train_bal.shape[0]} записів (phf={int(sum(y_train_bal))}, normal={len(y_train_bal)-int(sum(y_train_bal))})")

    if USE_PCA:
        print(f"Applying PCA -> {PCA_COMPONENTS} components (fit on train only)")
        pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
        X_train = pca.fit_transform(X_train_bal)
        X_test = pca.transform(X_test_raw)
    else:
        pca = None
        X_train = X_train_bal
        X_test = X_test_raw

    #навчання
    train_start = time.time()
    pnn = PNN(sigma=SIGMA)
    pnn.fit(X_train, y_train_bal)
    train_time = time.time() - train_start

    #прогнозування
    predict_start = time.time()
    y_pred = pnn.predict(X_test, chunk_size=CHUNK_SIZE)
    predict_time = time.time() - predict_start

    #метрики
    acc = accuracy_score(y_test_raw, y_pred)
    prec = precision_score(y_test_raw, y_pred, zero_division=0)
    rec = recall_score(y_test_raw, y_pred, zero_division=0)
    f1 = f1_score(y_test_raw, y_pred, zero_division=0)
    cm = confusion_matrix(y_test_raw, y_pred)

    print("=== Results (realistic: test set was NOT used in SMOTE) ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision (phf): {prec:.4f}")
    print(f"Recall (phf): {rec:.4f}")
    print(f"F1 (phf): {f1:.4f}")
    print("Confusion matrix:\n", cm)

    model_bundle = {
        'pnn': pnn,
        'pca': pca,
        'params': {'SIGMA': SIGMA, 'USE_PCA': USE_PCA, 'PCA_COMPONENTS': PCA_COMPONENTS}
    }
    with open(SAVE_MODEL, 'wb') as f:
        pickle.dump(model_bundle, f)
    print("Model saved to", SAVE_MODEL)

    total_time = time.time() - total_start
    print(f"\n⏱ Час виконання: load {load_time:.2f}s, train {train_time:.2f}s, predict {predict_time:.2f}s, total {total_time:.2f}s")

    return {
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        'train_time_s': train_time, 'predict_time_s': predict_time,
        'confusion_matrix': cm, 'total_time_s': total_time
    }

if __name__ == "__main__":
    results = main()