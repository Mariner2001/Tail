# Revisión del artículo: coeficientes direccionales de dependencia en colas en los vértices del cubo

## Manuscrito
- `Directional_tail_revised.tex`: manuscrito revisado, con los cambios en rojo. Para obtener la versión limpia, cambiar `\showrevtrue` por `\showrevfalse` (línea 31).
- `Directional_tail_revised.pdf`: compilación con los cambios en rojo.
- `Directional_tail_revised_clean.pdf`: la misma compilación sin marcas.
- `fig1_examples.png` … `fig8_application_trivariate.png`: las ocho figuras que incluye el `.tex`; tienen que estar en la misma carpeta que el `.tex`.

## Tablas
- `tables_tail_coefficients.csv`: Tablas 1 y 2 (Sección 4.2).
- `application_tables.csv`: Tablas 3, 4 y 5 (Sección 5).

## Datos (`data/`)
- `IAG.csv`, `Ryanair.csv`, `Brent.csv`: precios diarios descargados de Yahoo Finance (IAG.MC, RYA.IR y BZ=F), del 20/12/2021 al 31/08/2026.
- `pseudo_observaciones_1152.csv`: pseudo-observaciones de los residuos estandarizados (n = 1152), con sus fechas. Son las que usa la Sección 5.
- `ljung_box.csv`: tests de Ljung–Box con 10 retardos sobre los residuos y sus cuadrados.

## Código (`code/`)
Requiere Python 3 con numpy, scipy, pandas y matplotlib. `prepare_data.py` necesita además arch y statsmodels.

- `dtcf_lib.py`: funciones comunes. Incluye:
  - generadores de Clayton, Frank y Gumbel;
  - DTCF exacta a lo largo de la α-diagonal;
  - calibración de θ a la β direccional de Blomqvist;
  - simulación por el algoritmo de Marshall–Olkin;
  - estimador por rangos.
- `make_figures.py`: genera las Figuras 1–6 y las Tablas 1–2.

  ```
  python code/make_figures.py carpeta_salida
  ```

- `verify_claims.py`: comprueba numéricamente los valores teóricos citados en el texto, como los límites de los ejemplos, la cópula t y las constantes de las figuras.

  ```
  python code/verify_claims.py
  ```

- `prepare_data.py`: hace los pasos 1–5 de la Sección 5 a partir de los precios:
  1. alinea las tres series en los días de cotización comunes, de enero de 2022 a agosto de 2026;
  2. calcula los 1153 rendimientos logarítmicos;
  3. filtra cada serie con un AR(1)-GJR-GARCH(1,1) con innovaciones t;
  4. obtiene las pseudo-observaciones de los 1152 residuos estandarizados;
  5. hace los tests de Ljung–Box.

  ```
  python code/prepare_data.py data/IAG.csv data/Ryanair.csv data/Brent.csv data
  ```

- `application.py`: genera las Tablas 3–5 y las Figuras 7–8 a partir de las pseudo-observaciones. Usa 1000 réplicas bootstrap con semilla 20261206.

  ```
  python code/application.py data/pseudo_observaciones_1152.csv carpeta_salida
  ```

En el código, los resultados del artículo se citan por su etiqueta LaTeX (por ejemplo, `eq:est`), no por su número, porque la numeración cambia al compilar.
