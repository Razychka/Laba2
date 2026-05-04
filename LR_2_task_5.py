import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import train_test_split   # ВИПРАВЛЕННЯ 1
from sklearn import metrics
from sklearn.metrics import confusion_matrix
from io import BytesIO
import seaborn as sns
import matplotlib.pyplot as plt

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)
clf = RidgeClassifier(tol=1e-2, solver="sag")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("===== Показники якості Ridge-класифікатора (Iris) =====")
print(f"Accuracy  (Акуратність):    {np.round(metrics.accuracy_score(y_test, y_pred), 4)}")
print(f"Precision (Точність):       {np.round(metrics.precision_score(y_test, y_pred, average='weighted'), 4)}")
print(f"Recall    (Повнота):        {np.round(metrics.recall_score(y_test, y_pred, average='weighted'), 4)}")
print(f"F1 Score  (F1-міра):        {np.round(metrics.f1_score(y_test, y_pred, average='weighted'), 4)}")
print(f"Cohen Kappa Score:          {np.round(metrics.cohen_kappa_score(y_test, y_pred), 4)}")
print(f"Matthews Corrcoef (MCC):    {np.round(metrics.matthews_corrcoef(y_test, y_pred), 4)}")

print("\n\t\tClassification Report:")
# ВИПРАВЛЕННЯ 4: правильний порядок — спочатку y_test, потім y_pred
print(metrics.classification_report(y_test, y_pred,
                                     target_names=iris.target_names))

mat = confusion_matrix(y_test, y_pred)

sns.set(font_scale=1.2)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(mat.T, square=True, annot=True, fmt='d', cbar=False,
            xticklabels=iris.target_names,
            yticklabels=iris.target_names,
            cmap='Blues', ax=ax)
ax.set_xlabel('True label (справжній клас)')
ax.set_ylabel('Predicted label (передбачений клас)')
ax.set_title('Confusion Matrix — Ridge Classifier (Iris)')
plt.tight_layout()

# Зберегти як JPG (як вимагає завдання)
plt.savefig("Confusion.jpg", dpi=150)
print("Матриця плутанини збережена: Confusion.jpg")

# Зберегти як SVG у BytesIO
f = BytesIO()
plt.savefig(f, format="svg")
print("SVG збережений у пам'яті (BytesIO)")

plt.show()