"""Descarga el recorte de OISST del reto 1 (2 a 14 N, 95 a 78 O), un archivo por año.

Se puede interrumpir y volver a lanzar: los años ya descargados se saltan.
Uso: python descargar_sst.py [directorio de salida]
"""

import sys
import time
from pathlib import Path

import xarray as xr

URL = "https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2.highres/sst.day.mean.{}.nc"
FIRST_YEAR, LAST_YEAR = 1982, 2025
# El servidor corta las peticiones que pasan de un minuto; 30 días tardan unos 10 s.
DAYS_PER_REQUEST = 30
RETRIES = 5


def load_with_retries(piece: xr.DataArray) -> xr.DataArray:
    for attempt in range(RETRIES):
        try:
            return piece.load()
        except (OSError, RuntimeError):
            if attempt == RETRIES - 1:
                raise
            time.sleep(20 * (attempt + 1))
    raise AssertionError("unreachable")


def download_year(year: int, out: Path) -> None:
    sst = xr.open_dataset(URL.format(year)).sst.sel(lat=slice(2, 14), lon=slice(265, 282))
    parts = [
        load_with_retries(sst.isel(time=slice(i, i + DAYS_PER_REQUEST)))
        for i in range(0, sst.sizes["time"], DAYS_PER_REQUEST)
    ]
    # Se escribe con otro nombre y se renombra, para que un archivo a medias no cuente como descargado.
    partial = out.with_suffix(".part")
    xr.concat(parts, "time").to_netcdf(partial)
    partial.rename(out)


def main() -> None:
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "datos")
    outdir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        out = outdir / f"sst_{year}.nc"
        if out.exists():
            continue
        download_year(year, out)
        print(year, f"{time.time() - start:.0f} s", flush=True)
    merged = outdir / f"sst_cr_{FIRST_YEAR}_{LAST_YEAR}.nc"
    years = [outdir / f"sst_{y}.nc" for y in range(FIRST_YEAR, LAST_YEAR + 1)]
    xr.concat([xr.open_dataset(p).load() for p in years], "time").to_netcdf(
        merged, encoding={"sst": {"zlib": True, "complevel": 4}}
    )
    print("listo:", merged, f"{merged.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
