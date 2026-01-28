import numpy as np

class TwoLayerPerceptron:
    def __init__(self, learning_rate):
        # Ваги першого шару (два входи -> один нейрон)
        self.w1 = np.random.randn(2)  # 2 ваги
        self.b1 = np.random.randn()   # bias прихованого нейрона

        # Ваги другого шару (один прихований нейрон -> вихід)
        self.w2 = np.random.randn()
        self.b2 = np.random.randn()

        self.lr = learning_rate

    def forward(self, x):
        """Прямий прохід"""
        # Прихований шар
        h = np.dot(self.w1, x) + self.b1   # тут act(h) = h (лінійна активація)
        # Вихідний шар
        y_hat = self.w2 * h + self.b2
        return h, y_hat

    def train(self, X, y, epochs):
        for _ in range(epochs):
            for xi, target in zip(X, y):
                # Прямий прохід
                h, y_hat = self.forward(xi)

                # Помилка
                error = target - y_hat

                # --- Оновлення ваг вихідного шару ---
                self.w2 += self.lr * error * h
                self.b2 += self.lr * error

                # --- Оновлення ваг прихованого шару ---
                # враховуємо похідну помилки по h
                dh = error * self.w2
                self.w1 += self.lr * dh * xi
                self.b1 += self.lr * dh

    def predict(self, X):
        return np.array([self.forward(xi)[1] for xi in X])


# --- Генерація даних ---
np.random.seed(42)

# Навчальні дані (100 прикладів)
X_train = np.random.randint(-10, 11, (100, 2))
y_train = X_train[:, 0] + X_train[:, 1]

# Тестові дані (25 прикладів)
X_test = np.random.randint(-10, 11, (25, 2))
y_test = X_test[:, 0] + X_test[:, 1]

# --- Створення і навчання персептрону ---
mlp = TwoLayerPerceptron(learning_rate=0.001)
mlp.train(X_train, y_train, epochs=100)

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
