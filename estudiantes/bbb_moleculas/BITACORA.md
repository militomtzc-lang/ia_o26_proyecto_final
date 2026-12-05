# Bitácora

Una fila por entrada. La evidencia es un link (https://…) o un archivo de esta carpeta
(por ejemplo `evidencia/2026-11-20-prueba.png`). Sin evidencia, la fila no cuenta.
Lo que ya queda en GitHub (commits, PRs, issues) no hace falta copiarlo aquí.
No subas caras ni datos personales: el repo es público.

| fecha | login | qué hice | evidencia |
|---|---|---|---|
| 2026-12-02 | militomtzc-lang | Script de descarga de BBBP en SMILES; 2050 moléculas verificadas | scripts/descargar_datos.py |
| 2026-12-02 | militomtzc-lang | Limpieza de BBBP (1928 moléculas), splits azar/scaffold y primera tabla de resultados con 10 semillas | resultados/resumen.md |
| 2026-12-04 | santilopq | Entorno Python 3.12 con 29 paquetes instalados con `--require-hashes`; los 29 hashes contrastados contra PyPI por un canal que no pasa por la inspección TLS local, sin discrepancias | requirements-lock.txt |
| 2026-12-04 | santilopq | Protocolo congelado de la segunda fase: dataset B3DB, splits por Butina a Tanimoto 0.6, orden canónico por InChIKey con checksum, ROC-AUC y accuracy balanceada por fold | README.md |
| 2026-12-04 | santilopq | Pipeline 04→05→06 corriendo entero contra matrices sintéticas: benchmark, stacking NNLS y probing lineal. El encoder aleatorio saca peso exactamente 0.000 en los cinco folds y R² −0.017 | resultados/sintetico/stack_pesos_por_fold.csv |
| 2026-12-04 | santilopq | 32 tests sobre datos con resultado conocido: particiones de folds, checksums, desempeño de azar, imputación dentro del fold y que ningún cluster de Butina se parte entre folds. Los 32 pasan | tests/test_apilado.py |
| 2026-12-04 | santilopq | Tres figuras generadas y revisadas a ojo: benchmark con dispersión por fold, peso de stacking contra AUC en solitario, y heatmap de probing con escala divergente | figures/01_benchmark.png |
