import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import os

if not os.path.exists("outputs"):
    os.makedirs("outputs")

# =======================
# Nomor 1 - Regresi Linear
# =======================

data1 = pd.read_csv("Social_Network_Ads.csv")

X = data1[["Age"]]
y = data1["EstimatedSalary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train_s = sc.fit_transform(X_train)
X_test_s = sc.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_s, y_train)

pred = lr.predict(X_test_s)

mse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("Hasil Regresi Linear")
print("MSE :", mse)
print("R2  :", r2)
print("Koef :", lr.coef_)
print("Intercept :", lr.intercept_)

# plot garis regresi
xx = np.linspace(data1["Age"].min(), data1["Age"].max(), 100).reshape(-1,1)
xx_s = sc.transform(xx)
yy = lr.predict(xx_s)

plt.figure(figsize=(7,5))
plt.scatter(data1["Age"], data1["EstimatedSalary"], alpha=0.5)
plt.plot(xx, yy, color="red")
plt.xlabel("Age")
plt.ylabel("EstimatedSalary")
plt.title("Regresi Linear Age vs EstimatedSalary")
plt.savefig("outputs/nomor1_regresi.png")
plt.close()

with open("outputs/nomor1_results.txt","w") as f:
    f.write(f"MSE: {mse}\nR2: {r2}\nKoef: {lr.coef_}\nIntercept: {lr.intercept_}\n")


# =======================
# Nomor 2 - Naive Bayes
# =======================

data2 = pd.read_csv("Iris.csv")

if "Id" in data2.columns:
    data2 = data2.drop(columns=["Id"])

fitur = data2.iloc[:, :-1]
label = data2.iloc[:, -1]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    fitur, label, test_size=0.2, random_state=42, stratify=label
)

sc2 = StandardScaler()
X_train_s2 = sc2.fit_transform(X_train2)
X_test_s2 = sc2.transform(X_test2)

nb = GaussianNB()
nb.fit(X_train_s2, y_train2)

pred2 = nb.predict(X_test_s2)

acc = accuracy_score(y_test2, pred2)
cm = confusion_matrix(y_test2, pred2)
report = classification_report(y_test2, pred2)

print("\nHasil Naive Bayes")
print("Akurasi :", acc)
print("Confusion Matrix:\n", cm)
print(report)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d")
plt.title("Confusion Matrix Naive Bayes")
plt.savefig("outputs/nomor2_confusion_matrix.png")
plt.close()

with open("outputs/nomor2_results.txt","w") as f:
    f.write(f"Akurasi: {acc}\n\nCM:\n{cm}\n\nReport:\n{report}")
