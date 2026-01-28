import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics import mean_squared_error, mean_absolute_error

class PNN:
    """
    Клас для реалізації ймовірнісної нейронної мережі (PNN)
    для задачі апроксимації функцій (регресії).
    Працює з вхідними даними будь-якої розмірності.
    """
    def __init__(self, std_dev):
        """
        Args:
            std_dev (float): Стандартне відхилення (sigma, σ) для гаусового ядра.
        """
        if std_dev <= 0:
            raise ValueError("Стандартне відхилення (std_dev) має бути додатним числом.")
        self.std_dev = std_dev
        self.X_train = None
        self.y_train = None

    def train(self, X_train, y_train):
        """
        Режим навчання
        Args:
            X_train (np.array): Вхідні вектори навчальної вибірки (n_samples, n_features).
            y_train (np.array): Вихідні значення для навчальної вибірки (n_samples,).
        """
        self.X_train = X_train
        self.y_train = y_train
        print("Мережа навчена. Навчальні дані збережено.")

    def predict(self, X_test):
        """
        Режим розпізнавання
        Args:
            X_test (np.array): Вхідні вектори для передбачення (n_test_samples, n_features).
        """
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("Мережа не навчена. Викличте метод train() перед predict().")

        y_pred = []
        
        for x_test_point in X_test:
            # Розрахунок квадрату евклідової відстані до кожної навчальної точки.
            distances_sq = np.sum((x_test_point - self.X_train)**2, axis=1)
            kernels = np.exp(-distances_sq / (2 * self.std_dev**2))
            
            sum_of_kernels = np.sum(kernels)
            if sum_of_kernels == 0:
                prediction = np.mean(self.y_train)
            else:
                weighted_sum = np.dot(kernels, self.y_train)
                prediction = weighted_sum / sum_of_kernels
                
            y_pred.append(prediction)
            
        print("Передбачення завершено.")
        return np.array(y_pred)

if __name__ == "__main__":
    def target_function(x):
        return x[:, 0] + x[:, 1]

    np.random.seed(42)
    num_train_points = 600
    # Вхідні дані - 600 випадкових точок (x1, x2) в діапазоні [-10, 10]
    X_train = np.random.uniform(-10, 10, (num_train_points, 2))
    
    # шум
    noise_level = 0.8
    y_train = target_function(X_train) + np.random.normal(0, noise_level, size=num_train_points)

    grid_size = 30
    x1_range = np.linspace(-11, 11, grid_size)
    x2_range = np.linspace(-11, 11, grid_size)
    xx, yy = np.meshgrid(x1_range, x2_range)
    
    X_test = np.vstack([xx.ravel(), yy.ravel()]).T
    
    # справжні значення функції
    y_true_flat = target_function(X_test)
    Z_true = y_true_flat.reshape(xx.shape)

    sigma = 0.7 # згладжування
    pnn = PNN(std_dev=sigma)
    pnn.train(X_train, y_train)
    y_pred_flat = pnn.predict(X_test)
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    print(f"MSE (середня квадратична похибка): {mse:.4f}")
    print(f"MAE (середня абсолютна похибка): {mae:.4f}")
    
    Z_pred = y_pred_flat.reshape(xx.shape)

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(xx, yy, Z_true, alpha=0.5, cmap='viridis', label='Оригінальна функція y = x1 + x2')

    ax.scatter(X_train[:, 0], X_train[:, 1], y_train, color='red', s=40, depthshade=True, label='Навчальні дані (з шумом)')

    pnn_surf = ax.plot_surface(xx, yy, Z_pred, cmap='plasma')
    pnn_surf._facecolors2d=pnn_surf._facecolor3d
    pnn_surf._edgecolors2d=pnn_surf._edgecolor3d
    
    ax.set_title('Апроксимація функції y = x1 + x2 за допомогою PNN', fontsize=16)
    ax.set_xlabel('X1', fontsize=12)
    ax.set_ylabel('X2', fontsize=12)
    ax.set_zlabel('Y', fontsize=12)
    ax.view_init(elev=20, azim=-65) # кут огляду
    
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_elements = [Line2D([0], [0], color='w', markerfacecolor='red', marker='o', markersize=10, label='Навчальні дані'),
                       Patch(facecolor=plt.cm.viridis(0.5), edgecolor='grey', label='Оригінальна функція'),
                       Patch(facecolor=plt.cm.plasma(0.5), edgecolor='grey', label=f'Апроксимація PNN (σ={sigma})')]
    ax.legend(handles=legend_elements)

    plt.show()

    plt.figure(figsize=(6,6))
    plt.scatter(y_true_flat, y_pred_flat, alpha=0.6, color='purple')
    plt.plot([y_true_flat.min(), y_true_flat.max()],
            [y_true_flat.min(), y_true_flat.max()],
            'r--', label='ідеальне передбачення')
    plt.xlabel('Справжнє значення y')
    plt.ylabel('Передбачене PNN значення')
    plt.title('Порівняння істинних та передбачених значень')
    plt.legend()
    plt.grid(True)
    plt.show()
