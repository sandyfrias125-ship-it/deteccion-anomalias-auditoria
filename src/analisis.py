"""Deteccion de transacciones anomalas (fraude) con enfoque de auditoria.

Compara un modelo NO supervisado (Isolation Forest) contra uno supervisado
(Regresion Logistica) y evalua los resultados de forma critica con metricas
adecuadas para datos muy desbalanceados.

Uso:  python src/analisis.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEMILLA = 42
RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados"
SALIDA.mkdir(exist_ok=True)


def cargar_datos() -> pd.DataFrame:
    """Credit Card Fraud (ULB), transacciones de 2 dias de sep. 2013."""
    df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame
    df["Class"] = df["Class"].astype(int)
    return df


def metricas_revision(y, puntaje, fracciones=(0.001, 0.005, 0.01)):
    """Si el equipo de auditoria solo puede revisar el X% de casos con mayor
    puntaje de riesgo, cuantos fraudes encuentra (recall) y con que precision."""
    orden = np.argsort(-puntaje)
    y_ord = np.asarray(y)[orden]
    total = y_ord.sum()
    out = {}
    for f in fracciones:
        k = max(1, int(len(y_ord) * f))
        hallados = int(y_ord[:k].sum())
        out[f"top_{f*100:g}%"] = {
            "casos_revisados": k,
            "fraudes_hallados": hallados,
            "recall": round(hallados / total, 3),
            "precision": round(hallados / k, 3),
        }
    return out


def main():
    df = cargar_datos()
    n, n_fraude = len(df), int(df["Class"].sum())
    print(f"Transacciones: {n:,} | fraudes: {n_fraude} ({n_fraude/n:.3%})")

    X = df.drop(columns="Class")
    y = df["Class"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEMILLA)

    esc = StandardScaler().fit(X_tr)
    Xtr, Xte = esc.transform(X_tr), esc.transform(X_te)

    # 1) No supervisado: no usa etiquetas para entrenar
    iso = IsolationForest(n_estimators=300, contamination="auto",
                          random_state=SEMILLA, n_jobs=-1).fit(Xtr)
    p_iso = -iso.score_samples(Xte)  # mayor = mas anomalo

    # 2) Supervisado de referencia
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, y_tr)
    p_lr = lr.predict_proba(Xte)[:, 1]

    base = y_te.mean()
    res = {"dataset": {"transacciones": n, "fraudes": n_fraude,
                       "tasa_fraude": round(n_fraude / n, 5),
                       "prueba": len(y_te), "fraudes_prueba": int(y_te.sum())},
           "linea_base_PR_AUC_azar": round(float(base), 5)}
    for nombre, p in [("IsolationForest_no_supervisado", p_iso),
                      ("RegresionLogistica_supervisada", p_lr)]:
        res[nombre] = {
            "PR_AUC": round(float(average_precision_score(y_te, p)), 3),
            "ROC_AUC": round(float(roc_auc_score(y_te, p)), 3),
            "revision_limitada": metricas_revision(y_te, p),
        }

    # Cuestionar el modelo: la "exactitud" engana con datos desbalanceados
    res["exactitud_si_todo_es_legitimo"] = round(1 - float(base), 4)

    # Que fraudes se le escapan al mejor modelo en el 1% de revision?
    p_mejor = p_lr if res["RegresionLogistica_supervisada"]["PR_AUC"] >= \
        res["IsolationForest_no_supervisado"]["PR_AUC"] else p_iso
    k = int(len(y_te) * 0.01)
    umbral = np.sort(p_mejor)[-k]
    perdidos = X_te[(y_te.values == 1) & (p_mejor < umbral)]
    res["fraudes_no_detectados_en_top_1%"] = {
        "cantidad": int(len(perdidos)),
        "monto_medio": round(float(perdidos["Amount"].mean()), 2) if len(perdidos) else None,
        "monto_medio_fraudes_detectados": round(float(
            X_te[(y_te.values == 1) & (p_mejor >= umbral)]["Amount"].mean()), 2),
    }

    (SALIDA / "resultados.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Grafico: curvas precision-recall
    plt.figure(figsize=(7, 5))
    for nombre, p, c in [("Isolation Forest (no supervisado)", p_iso, "#d95f02"),
                         ("Regresion logistica (supervisada)", p_lr, "#1b6ca8")]:
        pr, rc, _ = precision_recall_curve(y_te, p)
        plt.plot(rc, pr, label=f"{nombre} - AP={average_precision_score(y_te, p):.2f}", color=c)
    plt.axhline(base, ls="--", color="gray", label=f"Azar ({base:.3%})")
    plt.xlabel("Recall (fraudes encontrados)"); plt.ylabel("Precision")
    plt.title("Curva precision-recall en datos de prueba"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(SALIDA / "curva_precision_recall.png", dpi=150); plt.close()

    # Grafico: distribucion de montos
    plt.figure(figsize=(7, 4.5))
    bins = np.logspace(-1, 4, 40)
    plt.hist(df.loc[df.Class == 0, "Amount"].clip(lower=.1), bins=bins, alpha=.6,
             density=True, label="Legitimas", color="#1b6ca8")
    plt.hist(df.loc[df.Class == 1, "Amount"].clip(lower=.1), bins=bins, alpha=.6,
             density=True, label="Fraude", color="#d95f02")
    plt.xscale("log"); plt.xlabel("Monto (escala log)"); plt.ylabel("Densidad")
    plt.title("Distribucion de montos por clase"); plt.legend(); plt.tight_layout()
    plt.savefig(SALIDA / "distribucion_montos.png", dpi=150); plt.close()

    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
