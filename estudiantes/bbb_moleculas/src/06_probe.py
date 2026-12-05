"""Probing lineal: ridge de cada embedding a cada descriptor RDKit, R² por fold.

Incluye `encoder_aleatorio` como fila de control. Si una representación no
supera al encoder aleatorio en el probing, no tiene información estructural que
las huellas no tengan ya, y eso es la explicación del benchmark.

    python src/06_probe.py --raiz sintetico
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import hilos  # noqa: F401  DEBE importarse antes que numpy

from src import comun, probing


def main(argv=None) -> int:
    ap = comun.argumento_raiz(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    rutas = comun.rutas_de(a.raiz)

    import pandas as pd

    ctx = comun.cargar_contexto(rutas)

    ruta_desc = rutas.raiz / "descriptores.parquet"
    if not ruta_desc.is_file():
        raise FileNotFoundError(
            f"falta {ruta_desc}. Lo escribe 01_limpia.py (o el generador "
            "sintetico) con los descriptores RDKit de cada molecula."
        )
    tabla_desc = pd.read_parquet(ruta_desc)

    # Las filas del parquet de descriptores tienen que venir en el MISMO orden
    # canónico que las moléculas. Si no, el probing aprendería a predecir el
    # descriptor de otra molécula y daría R² cercano a cero sin que nada falle.
    if list(tabla_desc["inchikey"]) != ctx.claves:
        raise comun.ErrorDeChecksum(
            "descriptores.parquet no esta en el orden canonico de moleculas"
        )

    nombres_desc = [c for c in tabla_desc.columns if c != "inchikey"]
    descriptores = {c: tabla_desc[c].to_numpy() for c in nombres_desc}

    manifest = comun.leer_manifest(rutas)
    matrices = {
        n: comun.cargar_matriz(rutas, n, ctx.checksum) for n in sorted(manifest)
    }

    print(f"raiz          : {rutas.raiz}")
    print(f"representaciones: {len(matrices)}")
    print(f"descriptores  : {len(descriptores)}")
    print(f"folds         : {len(ctx.folds)}")
    print()

    filas = probing.tabla_probing(matrices, descriptores, ctx.folds)
    df = pd.DataFrame(filas)
    df.to_csv(rutas.resultados / "probing_por_fold.csv", index=False)

    # Media entre folds por celda del heatmap, que es lo que la figura 3 pinta.
    pivote = df.groupby(["representacion", "descriptor"])["r2"].mean().unstack()
    pivote = pivote[nombres_desc]  # orden estable de columnas
    pivote.to_csv(rutas.resultados / "probing_media.csv")

    print("R2 medio por representacion (sobre todos los descriptores):")
    for nombre, g in df.groupby("representacion"):
        print(f"  {nombre:20} {g['r2'].mean():+.3f}")
    print()
    print(f"escrito: {rutas.resultados / 'probing_por_fold.csv'}")
    print(f"escrito: {rutas.resultados / 'probing_media.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
