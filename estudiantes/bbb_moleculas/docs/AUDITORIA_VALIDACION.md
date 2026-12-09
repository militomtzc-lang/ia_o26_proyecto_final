# Auditoria de la validacion (resultados de 34ed0c5, repo en 574fbbe) - 8 dic

Script: `scripts/auditoria_validacion.py` (solo lee el repo; escribe en `~/auditoria_salida/`).
Corrido en la Mac de Emilio con el entorno `molfm`, usando ecfp4 (recalculada), chemberta y
chemberta_aleatorio. **No incluye Mordred** (esa matriz no estaba en esa maquina). Para correrlo,
`congelados/splits.json` debe copiarse a `datos/splits.json` (ver observacion 1).

## Que se verifico y resultado

| Prueba | Resultado |
|---|---|
| Butina recalculado desde cero vs `congelados/splits.json` | 2,681 clusters, identicos |
| Clusters partidos entre folds externos | 0 |
| Folds | 5 x 1,452; positivos 65.4-65.5 % en cada uno |
| InChIKeys repetidas entre folds | 0 (esqueletos de 14 car. compartidos: 1) |
| Pipeline real (`apilado.construir_p_del_fold`), AUC por fold de ecfp4 y chemberta | identico a `base_por_fold.csv` (ecfp4 .914/.915/.879/.891/.850; chemberta .910/.896/.878/.865/.815) |
| AUC interno vs externo | ecfp4 .883 vs .890; chemberta .871 vs .873; aleatorio .830 vs .834 |
| Etiquetas barajadas (1 permutacion global, semilla 12345), pipeline completo, 5 folds | AUC medio ecfp4 .498, chemberta .503, aleatorio .496, stack .493 |
| Lectura del codigo (nested CV, folds internos por cluster, P out-of-fold, NNLS solo sobre `p_train`, umbral elegido en OOF, imputacion y escalado dentro del Pipeline) | sin errores encontrados |

## Hallazgo para presentar (no es fuga)

Similitud maxima de cada molecula de test al train (Tanimoto ECFP4): 28 % < 0.4, 22 % 0.4-0.5,
31 % 0.5-0.6, 9 % 0.6-0.7, 10 % >= 0.7. Butina a 0.6 no impide vecinos >= 0.6 entre clusters distintos.

AUC por cubeta (predicciones de los 5 folds):

| similitud al train | n | chemberta | aleatorio | ecfp4 | stack (3 reps) |
|---|---:|---:|---:|---:|---:|
| < 0.4 | 2043 | .775 | .788 | .792 | .797 |
| 0.4-0.5 | 1597 | .826 | .780 | .840 | .833 |
| 0.5-0.6 | 2262 | .912 | .860 | .919 | .917 |
| 0.6-0.7 | 663 | .963 | .944 | .982 | .967 |
| >= 0.7 | 695 | .966 | .901 | .972 | .964 |

El rendimiento sube con la cercania al entrenamiento. En moleculas nuevas (< 0.4) ChemBERTa no
supera a las huellas ni al control aleatorio.

## Observaciones

1. `comun.rutas_reales()` busca `datos/splits.json`, pero los splits viven en `congelados/` y
   `datos/` esta en `.gitignore`: un clon limpio no corre 04/05/06 sin copiar el archivo. No se
   modifico `src/`; es decision de Santiago.
2. La C se elige con los mismos folds internos que generan `p_train` (documentado); no se midio
   optimismo.
3. Probing: Mordred contiene los descriptores RDKit objetivo, asi que R2 ~ 0.998 es casi tautologico.
4. Las diferencias entre representaciones (~0.01 AUC) son del orden de la dispersion entre folds;
   ecfp4 > chemberta en los 5 folds (de +.001 a +.035; en el fold 2 es un empate practico).

## Limitaciones

Solo 3 de las 5 matrices; una sola permutacion (no 20); la tabla por cubeta usa el stack de 3
representaciones, no el de 5. Si cambian los resultados antes del congelamiento, hay que volver a
correr el script.

## Anexo: permutacion de etiquetas con Mordred (9 dic)

Script: `scripts/permutacion_matriz.py` (corrido en la Mac de Emilio, entorno `molfm`). Las matrices
`mordred_sin_nan.npy` y `mordred_imputado.npy` vienen de la computadora de Santiago (no estan en git);
se comprobaron por sha256 contra los valores que Santiago envio (`6BF1989A...E097` y `CC22C8DB...DF36`)
y por forma (7260 x 898 y 7260 x 1613) contra `manifests/mordred_*.manifest.json`. Umbral fijado antes
de correr: |media - 0.50| <= 0.02. Protocolo: 20 permutaciones x 5 folds, regresion logistica C=0.01,
mediana de imputacion dentro de cada fold.

| Matriz | AUC medio con etiquetas barajadas | Distancia a 0.50 | Veredicto |
|---|---|---|---|
| mordred_sin_nan | 0.5012 | 0.0012 | OK |
| mordred_imputado | 0.4983 | 0.0017 | OK |

No se encontro senal por esta via. Limites: pipeline simplificado (no el loop interno completo) y
una sola corrida; no sustituye una permutacion con el pipeline completo para estas dos matrices.
En mordred_imputado el imputador descarta las columnas que quedan enteras en NaN en el train del fold.

## Anexo: pipeline real con mordred_imputado y AUC por tramo de similitud (9 dic)

Script: `scripts/auditoria_validacion_4matrices.py` (variante del anterior; acepta `MORDRED_IMPUTADO=ruta.npy`).
Cuatro matrices: ecfp4, chemberta, chemberta_aleatorio y mordred_imputado. **No incluye mordred_sin_nan**,
que no estaba en la maquina donde se corrio (solo se le hizo la permutacion). El AUC por fold de
mordred_imputado reproduce `base_por_fold.csv` (.917/.901/.887/.884/.867; media .891). Stack de estas 4 matrices:
.927/.910/.898/.893/.868, media .899 (el de las 5 matrices, en `stack_metricas_por_fold.csv`, es .898).

AUC agrupado por similitud maxima al train (predicciones de los 5 folds):

| similitud | n | chemberta | aleatorio | ecfp4 | mordred_imputado | stack (4) |
|---|---:|---:|---:|---:|---:|---:|
| < 0.4 | 2043 | .775 | .788 | .792 | .792 | .809 |
| 0.4-0.5 | 1597 | .826 | .780 | .840 | .864 | .865 |
| 0.5-0.6 | 2262 | .912 | .860 | .919 | .927 | .931 |
| 0.6-0.7 | 663 | .963 | .944 | .982 | .979 | .980 |
| >= 0.7 | 695 | .966 | .901 | .972 | .965 | .967 |

Por debajo de 0.6 (4,102 moleculas) y desde 0.6 (1,358): el AUC sube con la cercania al entrenamiento en las
cuatro representaciones; en moleculas nuevas (< 0.4) ChemBERTa no supera a las huellas ni a Mordred.
