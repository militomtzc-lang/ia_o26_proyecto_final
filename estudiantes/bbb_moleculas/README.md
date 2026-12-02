# Predicción de paso de la barrera hematoencefálica (BBBP)

Dada una molécula en formato SMILES, predecir si puede atravesar la barrera hematoencefálica.
Proyecto final de IA (ITAM, otoño 2026). Equipo: `militomtzc-lang` y `santilopq`.

## Cómo correrlo

```bash
docker compose up --build
```

Y luego abre <http://localhost:8000>. (Por ahora es el ejemplo de la plantilla; la app llega después del baseline.)

## Datos y modelos

- **BBBP** (Blood-Brain Barrier Penetration), de MoleculeNet: ~2 050 moléculas en SMILES con etiqueta binaria `p_np`
  (el CSV trae 2 050 filas; el artículo menciona 2 039 porque RDKit no puede leer ~11 SMILES).
- Fuente: <https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv> (Wu et al., MoleculeNet, 2018; original: Martins et al., 2012).
- Descarga (no se sube al repo; va en `datos/`, que está ignorado):

```bash
python scripts/descargar_datos.py
```

- Protocolo: *scaffold split* 80/10/10 con ROC-AUC, comparado contra separación al azar.
- Límites: dataset pequeño, etiquetas de fuentes distintas y ruido en los compuestos moderadamente activos.

## Cómo funciona

1. `src/datos.py`: limpia BBBP (SMILES inválidos, fragmento mayor, neutralizar, canonicalizar, deduplicar y quitar
   duplicados con etiquetas contradictorias: de 2 050 filas quedan 1 928) y calcula huellas Morgan y descriptores RDKit.
2. `src/evaluar.py`: compara tres separaciones 80/10/10: al azar, scaffold aleatorizado (con semilla) y scaffold
   determinista estilo MoleculeNet. Modelos: mayoritaria, TPSA+MW, regresión logística y random forest sobre huellas
   y descriptores. Métricas: ROC-AUC, PR-AUC, MCC y accuracy balanceada (umbral elegido en validación).
3. Pendiente: app web que dibuja la molécula y muestra la predicción con su incertidumbre; red sobre grafos opcional.

Para reproducir la tabla (necesita `pip install -r requirements.txt` y haber descargado los datos):

```bash
python -m src.evaluar --semillas 10   # escribe resultados/resultados.csv y resultados/resumen.md
```

## Resultados preliminares

Ver `resultados/resumen.md`. Resumen: con huellas, el AUC cae de ~0.92 (azar) a ~0.69 (scaffold determinista), y bajo
ese split un modelo de solo TPSA + peso molecular iguala al random forest. El scaffold aleatorizado es mucho más
benigno (~0.90). El scaffold determinista depende del orden de filas del CSV (desempate) y tiene una sola partición,
así que su desviación solo refleja la aleatoriedad del modelo.

## Reparto

- `militomtzc-lang`: datos, modelos y evaluación.
- `santilopq`: app, Docker y figuras.
- Los dos: revisión cruzada y ensayo de la presentación. Cada quien hace commits con su propia cuenta.
