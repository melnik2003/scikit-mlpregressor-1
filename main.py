import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor


def generate_dataset(start=0, end=8, step=0.01):
    """
    Генерирует DataFrame с данными по формуле y = sin(x) + x - cos(2*x)
    и добавляет полиномиальные и тригонометрические признаки
    """
    x = np.arange(start, end + step, step)
    y = np.sin(x) + x - np.cos(2 * x)
    data = pd.DataFrame({'x': x, 'y': y})

    # Дополнительные признаки
    data['x2'] = x ** 2
    data['x3'] = x ** 3
    data['sin_x'] = np.sin(x)
    data['cos_2x'] = np.cos(2 * x)

    return data


def train_neural_network(data, hidden_neurons=(20, 10), max_iter=5000, random_state=42):
    """
    Обучает нейронную сеть:
    - два скрытых слоя
    - tanh активация
    - регуляризация alpha=0.001
    - масштабирование входов и выхода
    """
    X = data.drop(columns=['y']).values
    y = data['y'].values.reshape(-1, 1)

    # Масштабирование
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)

    nn = MLPRegressor(
        hidden_layer_sizes=hidden_neurons,
        activation='tanh',
        solver='adam',
        alpha=0.001,
        learning_rate='adaptive',
        max_iter=max_iter,
        random_state=random_state
    )

    nn.fit(X_scaled, y_scaled.ravel())
    return nn, scaler_X, scaler_y


def predict_and_plot(data, nn, scaler_X, scaler_y):
    """
    Делает прогноз и строит графики фактических и прогнозируемых значений
    """
    X = data.drop(columns=['y']).values
    y_true = data['y'].values

    X_scaled = scaler_X.transform(X)
    y_pred_scaled = nn.predict(X_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    plt.figure(figsize=(8, 5))
    plt.plot(data['x'], y_true, color='blue', linewidth=3, label='Фактические')
    plt.scatter(data['x'], y_pred, color='red', s=10, label='Прогнозируемые')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.ylim(-2, 12)
    plt.legend()
    plt.show()


def run():
    data = generate_dataset()
    nn, scaler_X, scaler_y = train_neural_network(data)
    predict_and_plot(data, nn, scaler_X, scaler_y)


if __name__ == "__main__":
    run()
