import numpy as np
from pathlib import Path

N = 100_000
SHAPE = (N, N)
FILENAME = "matrix_100k_x_100k.dat"

CHUNK_ROWS = 1_000


def crear_matriz_ceros_unos(
    filepath: str | Path = FILENAME,
    shape: tuple[int, int] = SHAPE,
    chunk_rows: int = CHUNK_ROWS,
    seed: int | None = None,
) -> Path:
    if seed is not None:
        np.random.seed(seed)

    filepath = Path(filepath)
    n_rows, n_cols = shape

   
    memmap = np.memmap(
        filepath,
        dtype=np.uint8,
        mode="w+",
        shape=shape,
    )

    try:
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            block_rows = end - start
            block = np.random.randint(0, 2, size=(block_rows, n_cols), dtype=np.uint8)
            memmap[start:end, :] = block
            memmap.flush()  # asegurar escritura en disco
            print(f"  Filas {start:,} - {end:,} de {n_rows:,}")
    finally:
        del memmap 

    print(f"Matriz guardada en: {filepath.absolute()}")
    print(f"Tamaño esperado: ~{n_rows * n_cols / 1e9:.2f} GB")
    return filepath


if __name__ == "__main__":
    crear_matriz_ceros_unos(seed=42)
