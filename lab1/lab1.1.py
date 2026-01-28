import numpy as np

class Neuron:
    def __init__(self, n_inputs, learning_rate=0.01):
        self.w = np.random.randn(n_inputs)  # ваги
        self.b = np.random.randn()          # зсув (bias)
        self.lr = learning_rate             # швидкість навчання

    def forward(self, x):
        """Розпізнавання (прямий прохід)"""
        return np.dot(self.w, x) + self.b

    def train(self, X, y, epochs):
        """Навчання на наборах прикладів"""
        for _ in range(epochs):
            for xi, target in zip(X, y):
                output = self.forward(xi)
                error = target - output
                # оновлення ваг
                self.w += self.lr * error * xi
                self.b += self.lr * error

# ---- Генерація даних ----
np.random.seed(42)

# 100 навчальних прикладів
X_train = np.random.randint(-10, 11, (100, 2))
y_train = X_train[:, 0] + X_train[:, 1]

# 25 тестових прикладів
X_test = np.random.randint(-10, 11, (25, 2))
y_test = X_test[:, 0] + X_test[:, 1]

# ---- Створення і навчання нейрону ----
neuron = Neuron(n_inputs=2, learning_rate=0.01)
neuron.train(X_train, y_train, epochs=50)

# ---- Тестування ----
predictions = np.array([neuron.forward(xi) for xi in X_test])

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
print("Прогнози нейрону:", np.round(predictions[:10], 2))
print("Відносні похибки (%):", np.round(relative_errors[:10], 2))
print("Середня похибка на тесті: {:.2f}%".format(np.mean(relative_errors)))
