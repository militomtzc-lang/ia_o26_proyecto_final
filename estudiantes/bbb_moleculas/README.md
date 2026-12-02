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

Pendiente. Plan: descriptores y huellas con RDKit → regresión logística / random forest (baseline) →
red sobre grafos → app web que dibuja la molécula y muestra la predicción con su incertidumbre.

## Reparto

- `militomtzc-lang`: datos, modelos y evaluación.
- `santilopq`: app, Docker y figuras.
- Los dos: revisión cruzada y ensayo de la presentación. Cada quien hace commits con su propia cuenta.
