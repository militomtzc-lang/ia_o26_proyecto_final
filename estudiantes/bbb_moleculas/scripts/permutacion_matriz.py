"""Permutacion de etiquetas sobre UNA matriz (probada con las dos de Mordred). Solo LEE el repo.

    python scripts/permutacion_matriz.py datos/embeddings/mordred_imputado.npy

Protocolo fijado antes de correr: 20 permutaciones x 5 folds externos, regresion logistica
C=0.01 (imputacion por mediana + estandarizacion dentro de cada fold), etiquetas de
entrenamiento barajadas, AUC contra las etiquetas reales del test, alerta si
|media global - 0.50| > 0.02. Usa un pipeline simplificado, no el loop interno completo.
Necesita datos/B3DB_classification.tsv y congelados/splits.json; aborta si el checksum de
la lista limpia no es 3575e74c...
"""
import sys, json, hashlib
from pathlib import Path
P = str(Path(__file__).resolve().parent.parent) + "/"
sys.path.insert(0, P)
import numpy as np, pandas as pd
from src import limpieza
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

b3 = pd.read_csv(P + "datos/B3DB_classification.tsv", sep="\t")
d = {}
for s, e in zip(b3["SMILES"], b3["BBB+/BBB-"]):
    r = limpieza.estandarizar_mas_tautomero(str(s))
    if r:
        d.setdefault(r[2], set()).add(1 if str(e).strip() == "BBB+" else 0)
claves = sorted(k for k, v in d.items() if len(v) == 1)
chk = hashlib.sha256("\n".join(claves).encode()).hexdigest()
assert chk == "3575e74c8e95cbdc0d29bf6dbd035d7d9c3e4505571e06880b068dc0bc85be21", chk
y = np.array([next(iter(d[k])) for k in claves])
sp = json.load(open(P + "congelados/splits.json"))
assert sp["checksum_moleculas"] == chk
folds = [np.asarray(f) for f in sp["folds_externos"]]
X = np.load(sys.argv[1])
assert X.shape[0] == len(y), X.shape
print("matriz", X.shape, X.dtype, "NaN:", int(np.isnan(X).sum()), "positivos", round(y.mean(), 3), flush=True)
UMBRAL = 0.02
NPERM = 20
rng = np.random.default_rng(42)
res = []
for k, te in enumerate(folds):
    tr = np.setdiff1d(np.arange(len(y)), te)
    a = []
    for _ in range(NPERM):
        yp = rng.permutation(y[tr])
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=0.01, max_iter=1000)).fit(X[tr], yp)
        a.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    res.append(a)
    print(f"fold {k}: media {np.mean(a):.4f} sd {np.std(a, ddof=1):.4f} rango [{min(a):.3f},{max(a):.3f}]", flush=True)
m = np.mean([np.mean(a) for a in res])
print(f"MEDIA GLOBAL {m:.4f} |media-0.5|={abs(m-.5):.4f} umbral {UMBRAL} ->", "OK" if abs(m - .5) <= UMBRAL else "ALERTA")
