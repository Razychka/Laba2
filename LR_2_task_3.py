import pandas as pd
import numpy as np
from matplotlib import pyplot
from pandas.plotting import scatter_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# 1. Завантаження датасету
# Використовуємо пряме посилання на CSV-файл
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/iris.csv"
names = ['sepal-length', 'sepal-width', 'petal-length', 'petal-width', 'class']
dataset = pd.read_csv(url, names=names)

# 2. Дослідження та візуалізація даних
print("--- Форма датасету ---")
print(dataset.shape)

print("\n--- Перші 10 рядків ---")
print(dataset.head(10))

print("\n--- Статистичне зведення ---")
print(dataset.describe())

print("\n--- Розподіл за класами ---")
print(dataset.groupby('class').size())

# Побудова графіків
dataset.plot(kind='box', subplots=True, layout=(2,2), sharex=False, sharey=False)
pyplot.suptitle("Діаграма розмаху (Boxplot)")
pyplot.show()

dataset.hist()
pyplot.suptitle("Гістограми розподілу")
pyplot.show()

scatter_matrix(dataset)
pyplot.suptitle("Матриця розсіювання")
pyplot.show()

# 3. Розділення датасету на навчальну та контрольну вибірки
array = dataset.values
X = array[:, 0:4]
y = array[:, 4]
X_train, X_validation, Y_train, Y_validation = train_test_split(X, y, test_size=0.20, random_state=1)

# 4. Побудова моделей
models = []
# Виправлено: використовуємо lbfgs та збільшуємо ітерації для сумісності з багатокласовістю
models.append(('LR', LogisticRegression(solver='lbfgs', max_iter=1000)))
models.append(('LDA', LinearDiscriminantAnalysis()))
models.append(('KNN', KNeighborsClassifier()))
models.append(('CART', DecisionTreeClassifier()))
models.append(('NB', GaussianNB()))
models.append(('SVM', SVC(gamma='auto')))

# Оцінка моделей
results = []
model_names = []

print("\n--- Результати навчання та крос-валідації ---")
for name, model in models:
    # Налаштування 10-кратної крос-валідації
    kfold = StratifiedKFold(n_splits=10, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, Y_train, cv=kfold, scoring='accuracy')
    results.append(cv_results)
    model_names.append(name)
    print(f'{name}: {cv_results.mean():.6f} ({cv_results.std():.6f})')

# Порівняння алгоритмів на графіку
pyplot.boxplot(results, labels=model_names)
pyplot.title('Порівняння точності алгоритмів')
pyplot.show()

# 5. Створення прогнозу на контрольній вибірці (використовуємо SVM)
print("\n--- Фінальна перевірка моделі SVM ---")
model = SVC(gamma='auto')
model.fit(X_train, Y_train)
predictions = model.predict(X_validation)

# Оцінка якості
print(f"Точність (Accuracy): {accuracy_score(Y_validation, predictions)}")
print("\nМатриця помилок (Confusion Matrix):")
print(confusion_matrix(Y_validation, predictions))
print("\nЗвіт про класифікацію (Classification Report):")
print(classification_report(Y_validation, predictions))

# 6. Прогноз для нової квітки (Крок 8)
# Дані: довжина чашолистка 5, ширина 2.9, довжина пелюстки 1, ширина 0.2
X_new = np.array([[5.0, 2.9, 1.0, 0.2]])
prediction = model.predict(X_new)
print(f"\n--- Прогноз для нової квітки ---")
print(f"Характеристики: {X_new}")
print(f"Передбачений клас: {prediction[0]}")