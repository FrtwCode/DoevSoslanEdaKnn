import os
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Устанавливаем стиль графиков
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

# Создаем папку для графиков
os.makedirs('HR_src', exist_ok=True)

# Функция для сохранения графика
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(f"HR_src/{filename}", bbox_inches='tight', dpi=300)
    plt.close()
    print(f"График сохранен: HR_src/{filename}")

# 1. Гистограммы распределения признаков по Attrition
def plot_attrition_histograms(data):
    if 'Attrition' not in data.columns:
        print("Предупреждение: Столбец 'Attrition' отсутствует в данных")
        return
    
    # Выбираем ключевые признаки для визуализации
    features = ['DistanceFromHome', 'Age', 'MonthlyIncome', 'YearsAtCompany', 
                'TotalWorkingYears', 'EnvironmentSatisfaction', 'JobSatisfaction']
    
    features = [f for f in features if f in data.columns]
    
    for feature in features:
        plt.figure(figsize=(10, 6))
        sns.histplot(data=data, x=feature, hue='Attrition', bins=30, kde=True, 
                    element='step', common_norm=False, palette='dark')
        plt.title(f'Распределение {feature} по оттоку сотрудников', fontsize=16)
        plt.xlabel(feature, fontsize=14)
        plt.ylabel('Количество', fontsize=14)
        save_plot(f'hist_{feature}_vs_attrition.png')

# 2. Тепловая карта корреляции
def plot_correlation_heatmap(data):
    numeric_data = data.select_dtypes(include=['int', 'float'])
    if numeric_data.empty:
        print("Предупреждение: Нет числовых признаков для построения корреляции")
        return
    
    plt.figure(figsize=(16, 14))
    correlation_matrix = numeric_data.corr()
    
    # Создаем маску для верхнего треугольника
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    
    sns.heatmap(
        correlation_matrix, 
        annot=True, 
        cmap='coolwarm', 
        vmin=-1, 
        vmax=1,
        mask=mask,
        square=True,
        linewidths=0.5,
        annot_kws={'size': 8},
        fmt=".2f"
    )
    
    plt.title('Тепловая карта корреляции числовых признаков', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    save_plot('correlation_heatmap.png')

# 3. Диаграмма распределения оттока по ключевым категориям
def plot_attrition_by_categories(data):
    categorical_features = ['Department', 'BusinessTravel', 'Gender', 'MaritalStatus', 'JobRole']
    categorical_features = [f for f in categorical_features if f in data.columns]
    
    for feature in categorical_features:
        plt.figure(figsize=(12, 8))
        sns.countplot(data=data, x=feature, hue='Attrition', palette='dark')
        plt.title(f'Отток сотрудников по {feature}', fontsize=16)
        plt.xlabel(feature, fontsize=14)
        plt.ylabel('Количество', fontsize=14)
        plt.xticks(rotation=45)
        plt.legend(title='Отток', loc='best')
        save_plot(f'attrition_by_{feature.lower()}.png')

# 4. Сводные статистики по оттоку
def plot_summary_statistics(data):
    if 'Attrition' not in data.columns:
        return
    
    # Распределение оттока
    plt.figure(figsize=(8, 8))
    attrition_counts = data['Attrition'].value_counts()
    colors = sns.color_palette("pastel")[0:2]
    
    plt.pie(attrition_counts, 
            labels=['Остаются', 'Увольняются'], 
            autopct='%1.1f%%', 
            colors=colors,
            explode=(0, 0.1),
            startangle=90)
    plt.title('Общее распределение оттока сотрудников', fontsize=16)
    save_plot('attrition_overall_pie.png')
    
    # Средние значения по ключевым признакам
    numeric_cols = ['MonthlyIncome', 'JobSatisfaction', 'EnvironmentSatisfaction', 
                    'WorkLifeBalance', 'Age', 'TotalWorkingYears']
    numeric_cols = [col for col in numeric_cols if col in data.columns]
    
    if numeric_cols:
        summary_stats = data.groupby('Attrition')[numeric_cols].mean().reset_index()
        summary_stats = summary_stats.melt(id_vars='Attrition', var_name='Feature', value_name='MeanValue')
        
        plt.figure(figsize=(14, 8))
        sns.barplot(data=summary_stats, x='Feature', y='MeanValue', hue='Attrition', palette='dark')
        plt.title('Средние значения ключевых признаков по оттоку', fontsize=16)
        plt.xlabel('Признаки', fontsize=14)
        plt.ylabel('Среднее значение', fontsize=14)
        plt.xticks(rotation=45)
        plt.legend(title='Отток')

# Основной код выполнения
if __name__ == "__main__":
    try:
        print("Начало анализа данных об оттоке сотрудников...")
        
        # Загрузка данных
        data = pd.read_csv("employee.xls")
        print(f"Данные успешно загружены. Размер: {data.shape}")
        
        # Предварительная обработка данных
        print("Предварительная обработка данных...")
        
        # Кодирование целевой переменной Attrition
        data['Attrition'] = LabelEncoder().fit_transform(data['Attrition'])
        
        # Удаляем бесполезные столбцы
        columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
        columns_to_drop = [col for col in columns_to_drop if col in data.columns]
        data.drop(columns_to_drop, axis=1, inplace=True)
        
        # Анализ распределения целевой переменной
        attrition_rate = data['Attrition'].mean()
        print(f"Процент оттока сотрудников: {attrition_rate:.2%}")
        
        # Визуализация распределения исходных данных
        print("\nСоздание визуализаций...")
        plot_attrition_histograms(data)
        plot_attrition_by_categories(data)
        plot_correlation_heatmap(data)
        plot_summary_statistics(data)
        
        print("\n" + "=" * 60)
        print("Анализ данных об оттоке сотрудников завершен успешно!")
        print(f"Все графики сохранены в папку: HR_src/")
        print("=" * 60)
    
    except FileNotFoundError:
        print("Ошибка: Файл с данными не найден. Проверьте путь к данным.")
    
    except Exception as e:
        print(f"Критическая ошибка: {str(e)}")
        import traceback
        traceback.print_exc()