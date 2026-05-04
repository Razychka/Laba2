import numpy as np
from sklearn import preprocessing
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
import matplotlib.pyplot as plt

# ── 1. Завантаження та підготовка даних ───────────────────
input_file = r'D:\4kurs\ai\laba 2\income_data.txt'
X_raw = []
count_class1 = count_class2 = 0
max_datapoints = 25000

with open(input_file, 'r') as f:
    for line in f.readlines():
        if count_class1 >= max_datapoints and count_class2 >= max_datapoints:
            break
        if '?' in line:
            continue
        data = line.strip().split(', ')
        if len(data) < 15:
            continue
        label = data[-1].replace('.', '')
        if label == '<=50K' and count_class1 < max_datapoints:
            X_raw.append(data); count_class1 += 1
        elif label == '>50K' and count_class2 < max_datapoints:
            X_raw.append(data); count_class2 += 1

print(f"Зчитано: <=50K — {count_class1}, >50K — {count_class2}")

X_raw = np.array(X_raw)
label_encoder = []
X_encoded = np.empty(X_raw.shape)

for i, item in enumerate(X_raw[0]):
    if item.strip().lstrip('-').isdigit():
        X_encoded[:, i] = X_raw[:, i].astype(int)
    else:
        le = preprocessing.LabelEncoder()
        X_encoded[:, i] = le.fit_transform(X_raw[:, i])
        label_encoder.append(le)

X = X_encoded[:, :-1].astype(int)
y = X_encoded[:, -1].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=1
)

# ── 2. Визначення 6 моделей ───────────────────────────────
models = [
    ('LR',   LogisticRegression(max_iter=500, solver='liblinear')),
    ('LDA',  LinearDiscriminantAnalysis()),
    ('KNN',  KNeighborsClassifier()),
    ('CART', DecisionTreeClassifier()),
    ('NB',   GaussianNB()),
    ('SVM',  SVC(gamma='auto', kernel='rbf')),
]

# ── 3. Крос-валідація (10-fold Stratified) ────────────────
results = []
names   = []

print("\n--- Результати крос-валідації (Accuracy, 10-fold Stratified) ---")
for name, model in models:
    kfold = StratifiedKFold(n_splits=10, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, y_train,
                                  cv=kfold, scoring='accuracy')
    results.append(cv_results)
    names.append(name)
    print(f"{name:5s}: {cv_results.mean()*100:.2f}%  (σ={cv_results.std()*100:.2f}%)")

# ── 4. Порівняльна діаграма ───────────────────────────────
plt.figure(figsize=(10, 5))
plt.boxplot(results, labels=names)
plt.title('Algorithm Comparison — Income Dataset\n(10-fold Stratified CV Accuracy)')
plt.ylabel('Accuracy')
plt.xlabel('Алгоритм')
plt.tight_layout()
plt.savefig('income_algorithm_comparison.png', dpi=150)
plt.show()
print("Збережено: income_algorithm_comparison.png")

# ── 5. Повна оцінка на тестовій вибірці ───────────────────
print("\n--- Показники якості на тестовій вибірці ---")
print(f"{'Метод':<6} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}")
print("-" * 47)

best_name  = ''
best_score = 0.0

for name, model in models:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    print(f"{name:<6} {acc*100:>8.2f}% {prec*100:>9.2f}% {rec*100:>7.2f}% {f1*100:>7.2f}%")
    if acc > best_score:
        best_score = acc
        best_name  = name

print(f"\nНайкращий класифікатор за Accuracy: {best_name} ({best_score*100:.2f}%)")

# ── 6. Детальний звіт для найкращого ─────────────────────
print(f"\n===== Детальний звіт для {best_name} =====")
best_model = dict(models)[best_name]
best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_test)
print(classification_report(y_test, y_pred_best,
                             target_names=['<=50K', '>50K'],
                             zero_division=0))
