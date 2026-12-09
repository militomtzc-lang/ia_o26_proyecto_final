"""Auditoria independiente de la validacion (NO escribe nada dentro del repo).

Corre con el entorno molfm, desde cualquier carpeta:
    python ~/borradores_bbb/checks/09_auditoria_validacion.py splits
    python ~/borradores_bbb/checks/09_auditoria_validacion.py real
    python ~/borradores_bbb/checks/09_auditoria_validacion.py permutada

splits    : recalcula Butina desde cero y lo compara con congelados/splits.json;
            comprueba que cada cluster vive en un solo fold y mide la similitud
            test->train residual.
real      : corre el pipeline REAL del repo (apilado.construir_p_del_fold) con
            ecfp4 / chemberta / chemberta_aleatorio, guarda las predicciones y
            reporta AUC por fold y por cubeta de similitud.
permutada : mismo pipeline con las etiquetas BARAJADAS (semilla fija). Si algo
            filtra informacion, el AUC sale > 0.5.
Todo se guarda en ~/borradores_bbb/checks/salida/.
"""
import sys
import time
from pathlib import Path

PROY = Path("/Users/emiliomartinez/ia_o26_proyecto_final/estudiantes/bbb_moleculas")
SALIDA = Path("/Users/emiliomartinez/borradores_bbb/checks/salida")
sys.path.insert(0, str(PROY))
from src import hilos  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import DataStructs  # noqa: E402
from scipy.optimize import nnls  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src import apilado, comun, particion, representaciones  # noqa: E402

SALIDA.mkdir(parents=True, exist_ok=True)
rutas = comun.rutas_reales()
ctx = comun.cargar_contexto(rutas)
tabla = pd.read_parquet(rutas.moleculas)
smiles = list(tabla["smiles"])
y = ctx.y
print(f"moleculas {ctx.n}, positivos {y.mean():.3f}, checksum {ctx.checksum[:8]}", flush=True)


def maxsim_test_train():
    huellas = particion.huellas_ecfp4_bits(smiles)
    ms = np.zeros(ctx.n)
    for fold in ctx.folds:
        te = np.asarray(fold)
        tr = np.setdiff1d(np.arange(ctx.n), te)
        huellas_tr = [huellas[i] for i in tr]
        for i in te:
            ms[i] = max(DataStructs.BulkTanimotoSimilarity(huellas[i], huellas_tr))
    return ms


CUBETAS = [(0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 1.01)]


def modo_splits():
    t = time.time()
    clusters = particion.clusters_butina(smiles)
    mios = {frozenset(c) for c in clusters}
    suyos = {frozenset(map(int, c)) for c in ctx.splits["clusters"]}
    print(f"clusters recalculados {len(mios)}, congelados {len(suyos)}, "
          f"identicos: {mios == suyos}  ({time.time()-t:.0f}s)")
    fold_de = np.full(ctx.n, -1)
    for k, f in enumerate(ctx.folds):
        fold_de[f] = k
    partidos = sum(1 for c in suyos if len({fold_de[i] for i in c}) > 1)
    print(f"clusters partidos entre folds: {partidos}")
    print(f"tamano de folds: {[len(f) for f in ctx.folds]}")
    print(f"%positivos por fold: {[round(float(y[f].mean()), 3) for f in ctx.folds]}")
    claves_por_fold = [set(np.array(ctx.claves)[f]) for f in ctx.folds]
    print("claves repetidas entre folds:",
          sum(len(claves_por_fold[a] & claves_por_fold[b])
              for a in range(5) for b in range(a + 1, 5)))
    esq = [set(k[:14] for k in c) for c in claves_por_fold]
    print("esqueletos (14 car.) compartidos entre folds:",
          sum(len(esq[a] & esq[b]) for a in range(5) for b in range(a + 1, 5)))
    ms = maxsim_test_train()
    np.save(SALIDA / "maxsim.npy", ms)
    print("similitud maxima test->train (todas las moleculas, por su fold):")
    print(f"  mediana {np.median(ms):.3f}, p90 {np.quantile(ms, .9):.3f}")
    for lo, hi in CUBETAS:
        n = int(((ms >= lo) & (ms < hi)).sum())
        print(f"  [{lo:.1f},{min(hi,1):.1f}) : {n} ({n/ctx.n:.1%})")


def correr(etiquetas, nombre_corrida):
    ecfp = representaciones.ecfp4_contada(smiles).astype(np.float32)
    mats = {
        "ecfp4": ecfp,
        "chemberta": comun.cargar_matriz(rutas, "chemberta", ctx.checksum),
        "chemberta_aleatorio": comun.cargar_matriz(rutas, "chemberta_aleatorio", ctx.checksum),
    }
    import os
    for nm, ev in (("mordred_sin_nan", "MORDRED_SIN_NAN"), ("mordred_imputado", "MORDRED_IMPUTADO")):
        if os.environ.get(ev):
            M = np.load(os.environ[ev]); assert M.shape[0] == ctx.n
            mats[nm] = M
    nombres = sorted(mats)
    pt = np.full((ctx.n, len(nombres)), np.nan)
    stack = np.full(ctx.n, np.nan)
    filas = []
    for k, f in enumerate(ctx.folds):
        t = time.time()
        te = np.asarray(f)
        tr = np.setdiff1d(np.arange(ctx.n), te)
        r = apilado.construir_p_del_fold(
            mats, etiquetas, tr, te, fold=k, grupos=ctx.grupos, n_folds_internos=3)
        w, _ = nnls(r.p_train, r.y_train)
        pt[te] = r.p_test
        stack[te] = r.p_test @ w
        for j, n in enumerate(nombres):
            filas.append({"fold": k, "rep": n, "auc": roc_auc_score(r.y_test, r.p_test[:, j]),
                          "C": r.c_elegida[n],
                          "auc_interno_en_C": max(p["auc_interno_medio"] for p in r.curva_c[n]),
                          "peso": w[j]})
        filas.append({"fold": k, "rep": "stack", "auc": roc_auc_score(r.y_test, r.p_test @ w),
                      "C": np.nan, "auc_interno_en_C": np.nan, "peso": w.sum()})
        print(f"  fold {k} listo ({time.time()-t:.0f}s)", flush=True)
    df = pd.DataFrame(filas)
    df.to_csv(SALIDA / f"auc_por_fold_{nombre_corrida}_5.csv", index=False)
    pd.DataFrame(pt, columns=nombres).assign(stack=stack, y=etiquetas).to_csv(
        SALIDA / f"pred_test_{nombre_corrida}.csv", index=False)
    return df, pt, stack, nombres


def modo(etiquetas, nombre):
    df, pt, stack, nombres = correr(etiquetas, nombre)
    print(df.pivot(index="rep", columns="fold", values="auc").round(3)
          .assign(media=lambda d: d.mean(axis=1).round(3)).to_string())
    print("\nAUC interno maximo vs AUC externo (optimismo del tuning):")
    g = df[df.rep != "stack"].groupby("rep")[["auc_interno_en_C", "auc"]].mean().round(3)
    print(g.to_string())
    ms_path = SALIDA / "maxsim.npy"
    if ms_path.exists():
        ms = np.load(ms_path)
        print("\nAUC agrupado por cubeta de similitud test->train (predicciones de los 5 folds):")
        cols = nombres + ["stack"]
        allp = np.column_stack([pt, stack])
        for lo, hi in CUBETAS:
            m = (ms >= lo) & (ms < hi)
            if m.sum() > 30 and len(set(etiquetas[m])) == 2:
                aucs = [roc_auc_score(etiquetas[m], allp[m, j]) for j in range(len(cols))]
                print(f"  [{lo:.1f},{min(hi,1):.1f}) n={int(m.sum()):5d} "
                      + "  ".join(f"{c}={a:.3f}" for c, a in zip(cols, aucs)))


if __name__ == "__main__":
    modo_arg = sys.argv[1] if len(sys.argv) > 1 else "splits"
    if modo_arg == "splits":
        modo_splits()
    elif modo_arg == "real":
        modo(y, "real")
    elif modo_arg == "permutada":
        rng = np.random.default_rng(12345)
        modo(rng.permutation(y), "permutada")
    else:
        sys.exit("modo: splits | real | permutada")
