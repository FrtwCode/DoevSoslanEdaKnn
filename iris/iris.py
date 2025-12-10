# Импорт необходимых библиотек
import os
import warnings
warnings.filterwarnings("ignore")  # Игнорирование предупреждений для чистого вывода
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap  # Для создания цветовых карт
from sklearn import datasets  # Наборы данных sklearn
from sklearn.model_selection import train_test_split  # Разделение данных
from sklearn.preprocessing import StandardScaler  # Стандартизация признаков
from sklearn.neighbors import KNeighborsClassifier  # KNN-классификатор
from sklearn.svm import SVC  # SVM-классификатор
import xgboost as xgb  # Библиотека XGBoost

# Настройка стиля графиков
plt.rcParams['figure.figsize'] = (10, 6)  # Размер фигуры по умолчанию
plt.rcParams['font.size'] = 12  # Размер шрифта

# Создание директории для сохранения графиков
os.makedirs('iris_src', exist_ok=True)  # exist_ok=True предотвращает ошибку, если папка существует

# Функция сохранения графиков
def save_plot(filename):
    """
    Сохраняет текущий график в файл с заданным именем
    Параметры:
    filename (str): Имя файла для сохранения
    """
    plt.tight_layout()  # Автоматическая подгонка элементов графика
    plt.savefig(f"iris_src/{filename}", bbox_inches='tight', dpi=300)  # Сохранение с высоким разрешением
    plt.close()  # Закрытие текущего графика для освобождения памяти
    print(f"График сохранен: iris_src/{filename}")

# Загрузка данных Iris
iris = datasets.load_iris()
# Используем только два признака: длину и ширину лепестка (индексы 2 и 3)
X = iris.data[:, [2, 3]]  # Признаки
y = iris.target  # Целевая переменная (метки классов)

# Разделение данных на обучающую (70%) и тестовую (30%) выборки
# random_state=0 для воспроизводимости результатов
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Стандартизация признаков: приведение к среднему=0 и дисперсии=1
sc = StandardScaler()
sc.fit(X_train)  # Обучение стандартизатора на обучающих данных
X_train_std = sc.transform(X_train)  # Стандартизация обучающей выборки
X_test_std = sc.transform(X_test)  # Стандартизация тестовой выборки

# Функция визуализации областей принятия решений
def plot_decision_regions(X, y, classifier, title, filename, resolution=0.02):
    """
    Визуализация границ принятия решений классификатора
    Параметры:
    X - признаки для визуализации
    y - метки классов
    classifier - обученный классификатор
    title - заголовок графика
    filename - имя файла для сохранения
    resolution - шаг сетки для визуализации
    """
    # Настройка маркеров и цветов для разных классов
    markers = ('s', 'x', 'o')  # Формы маркеров для каждого класса
    colors = ('red', 'blue', 'lightgreen')  # Цвета для каждого класса
    cmap = ListedColormap(colors[:len(np.unique(y))])  # Создание цветовой карты
    
    # Определение границ графика
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    
    # Создание сетки для визуализации
    xx1, xx2 = np.meshgrid(
        np.arange(x1_min, x1_max, resolution),
        np.arange(x2_min, x2_max, resolution)
    )
    
    # Прогнозирование классов для всех точек сетки
    Z = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    Z = Z.reshape(xx1.shape)  # Преобразование в двумерный массив
    
    # Визуализация областей принятия решений
    plt.contourf(xx1, xx2, Z, alpha=0.4, cmap=cmap)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())
    
    # Визуализация обучающих данных
    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(
            x=X[y == cl, 0], 
            y=X[y == cl, 1],
            alpha=0.8, 
            c=colors[idx],
            marker=markers[idx], 
            label=iris.target_names[cl]  # Названия классов цветков
        )
    
    # Настройка подписей и легенды
    plt.xlabel('Длина лепестка [стандартизированная]')
    plt.ylabel('Ширина лепестка [стандартизированная]')
    plt.legend(loc='upper left')
    plt.title(title)
    save_plot(filename)  # Сохранение графика

# ===== ВИЗУАЛИЗАЦИЯ ИСХОДНЫХ ДАННЫХ =====
plt.figure()
markers = ('s', 'x', 'o')
colors = ('red', 'blue', 'lightgreen')

# Построение точек для каждого класса
for idx, cl in enumerate(np.unique(y)):
    plt.scatter(
        x=X[y == cl, 0], 
        y=X[y == cl, 1],
        c=colors[idx], 
        marker=markers[idx], 
        label=iris.target_names[cl]
    )

# Настройка графика исходных данных
plt.xlabel('Длина лепестка [см]')
plt.ylabel('Ширина лепестка [см]')
plt.legend(loc='upper left')
plt.title('Исходные данные Iris')
save_plot('iris_original_data.png')

# ===== KNN (k-ближайших соседей) =====
"""
KNN - алгоритм, который классифицирует объекты на основе голосования
ближайших соседей. Параметры:
n_neighbors=5 - количество соседей для голосования
p=2 - использование евклидова расстояния (p=1 - манхэттенское)
metric='minkowski' - обобщенная метрика расстояния
"""
knn = KNeighborsClassifier(n_neighbors=5, p=2, metric='minkowski')
knn.fit(X_train_std, y_train)  # Обучение модели

# Вывод точности модели
print('KNN: точность на обучающей выборке: {:.2f}'.format(knn.score(X_train_std, y_train)))
print('KNN: точность на тестовой выборке: {:.2f}'.format(knn.score(X_test_std, y_test)))

# Визуализация результатов KNN
plot_decision_regions(
    X_test_std, 
    y_test, 
    knn, 
    title='KNN: Области принятия решений (k=5)', 
    filename='knn_decision_regions.png'
)

# ===== SVM (Метод опорных векторов) =====
"""
SVM с RBF-ядром (радиальная базисная функция)
gamma=0.10 - параметр ядра, определяющий "влияние" каждого обучающего примера
C=1.0 - параметр регуляризации (чем меньше, тем больше регуляризация)
"""
svm = SVC(kernel='rbf', random_state=0, gamma=0.10, C=1.0)
svm.fit(X_train_std, y_train)

print('SVM: точность на обучающей выборке: {:.2f}'.format(svm.score(X_train_std, y_train)))
print('SVM: точность на тестовой выборке: {:.2f}'.format(svm.score(X_test_std, y_test)))

plot_decision_regions(
    X_test_std, 
    y_test, 
    svm, 
    title='SVM: Области принятия решений (RBF-ядро)', 
    filename='svm_decision_regions.png'
)

# ===== XGBoost =====
"""
XGBoost - градиентный бустинг деревьев решений
use_label_encoder=False - отключение устаревшего параметра
eval_metric='logloss' - метрика для оценки качества
"""
xgb_clf = xgb.XGBClassifier(
    use_label_encoder=False, 
    eval_metric='logloss', 
    random_state=0
)
xgb_clf.fit(X_train_std, y_train)

print('XGBoost: точность на обучающей выборке: {:.2f}'.format(xgb_clf.score(X_train_std, y_train)))
print('XGBoost: точность на тестовой выборке: {:.2f}'.format(xgb_clf.score(X_test_std, y_test)))

plot_decision_regions(
    X_test_std, 
    y_test, 
    xgb_clf, 
    title='XGBoost: Области принятия решений', 
    filename='xgboost_decision_regions.png'
)

print("\nВсе графики успешно сохранены в папку iris_src/")