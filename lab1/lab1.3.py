import numpy as np

# --- Активаційні функції ---
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    return sigmoid(x) * (1 - sigmoid(x))

class TwoLayerPerceptron231:
    def __init__(self, learning_rate):
        # Вхід -> прихований (2 -> 3)
        self.W1 = np.random.randn(2, 3)     # ваги (2 входи * 3 нейрони)
        self.b1 = np.random.randn(3)        # 3 біаси

        # Прихований -> вихід (3 -> 1)
        self.W2 = np.random.randn(3, 1)
        self.b2 = np.random.randn(1)

        self.lr = learning_rate

    def forward(self, x):
        """Прямий прохід"""
        self.z1 = np.dot(x, self.W1) + self.b1   # (1,3)
        self.h = sigmoid(self.z1)                # активація прихованого шару
        self.z2 = np.dot(self.h, self.W2) + self.b2  # (1,1)
        y_hat = self.z2  # вихід без активації (лінійний)
        return y_hat

    def train_online(self, X, y, epochs):
        """Онлайн навчання"""
        for _ in range(epochs):
            for xi, target in zip(X, y):
                # --- forward ---
                y_hat = self.forward(xi)

                # --- помилка ---
                error = target - y_hat  # (скаляр)

                # --- backward (градієнти) ---
                dW2 = self.h.reshape(-1,1) * error
                db2 = error

                dz1 = sigmoid_deriv(self.z1) * (self.W2.flatten() * error)
                dW1 = np.outer(xi, dz1)
                db1 = dz1

                # --- оновлення ваг ---
                self.W2 += self.lr * dW2
                self.b2 += self.lr * db2
                self.W1 += self.lr * dW1
                self.b1 += self.lr * db1

    def predict(self, X):
        return np.array([self.forward(xi) for xi in X]).flatten()


# --- Генерація даних ---
np.random.seed(42)

# Навчальні дані (100 прикладів)
X_train = np.random.randint(-10, 10, (100, 2))
y_train = X_train[:, 0] + X_train[:, 1]

# Тестові дані (25 прикладів)
X_test = np.random.randint(-10, 10, (25, 2))
y_test = X_test[:, 0] + X_test[:, 1]

# --- Створення і навчання ---
mlp = TwoLayerPerceptron231(learning_rate=0.001)
mlp.train_online(X_train, y_train, epochs=2000)

# --- Тестування ---
predictions = mlp.predict(X_test)

# ---- Обчислення похибки ----
relative_errors = []
for yt, yp in zip(y_test, predictions):
    if yt == 0:
        error = abs(yt - yp)  # абсолютна похибка
    else:
        error = abs((yt - yp) / yt) * 100
    relative_errors.append(error)
relative_errors = np.array(relative_errors)

print("Реальні значення:", y_test[:10])
print("Прогнози:", np.round(predictions[:10], 2))
print("Відносні похибки (%):", np.round(relative_errors[:10], 2))
print("Середня похибка на тесті: {:.2f}%".format(np.mean(relative_errors)))
