import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss


df = pd.read_csv("Compras.csv")

if "Identificador" in df.columns:
    df = df.drop(columns=["Identificador"])

if df["Sexo"].dtype == "object":
    lbl = LabelEncoder()
    df["Sexo"] = lbl.fit_transform(df["Sexo"]) 

X = df.drop(columns=["Compra"])
y = df["Compra"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.30, random_state=42
)

def evaluar_modelo(modelo, nombre):
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]  

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    logloss = log_loss(y_test, y_prob)

    print(f"=== Resultados {nombre} ===")
    print("Accuracy :", accuracy)
    print("AUC      :", auc)
    print("Log Loss :", logloss)
    print()


svm_rbf = SVC(kernel="rbf", probability=True, random_state=42)
evaluar_modelo(svm_rbf, "SVM Kernel RBF")

svm_linear = SVC(kernel="linear", probability=True, random_state=42)
evaluar_modelo(svm_linear, "SVM Kernel LINEAR")

svm_poly = SVC(kernel="poly", degree=3, probability=True, random_state=42)
evaluar_modelo(svm_poly, "SVM Kernel POLY (grado 3)")
