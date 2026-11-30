# Laboratorio UCV: Perceptrón multicapa para Churn

Implementación del laboratorio de clasificación de abandono de clientes con `MLPClassifier` de scikit-learn.

## Dataset

Usa el dataset **Telco Customer Churn** publicado en el [repositorio de IBM](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). El archivo se encuentra en `data/customer_churn.csv`.

## Ejecutar

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.main
.\.venv\Scripts\python.exe -m src.challenge
.\.venv\Scripts\python.exe -m pytest
```

`src.main` ejecuta el modelo base entregado en la guía y muestra accuracy. `src.challenge` entrena las arquitecturas `(8,)`, `(16, 8)` y `(32, 16, 8)` con la misma división estratificada de entrenamiento y prueba; escribe la comparación en `results/mit_challenge.csv`.

## Resultados del Reto MIT

| Arquitectura | Accuracy | Tiempo (s) | Parámetros entrenables |
|---|---:|---:|---:|
| `(8,)` | 0.7885 | 0.421 | 177 |
| `(16, 8)` | 0.7364 | 0.480 | 481 |
| `(32, 16, 8)` | 0.7392 | 0.654 | 1,345 |

En esta partición, `(8,)` obtuvo la mayor accuracy, entrenó en menos tiempo y tuvo menos parámetros. La elegiría para este caso por ofrecer el mejor resultado medido con menor complejidad; conviene confirmar la elección con nuevas particiones antes de producción.

## Pruebas y automatización

Las pruebas están en `tests/`. GitHub Actions instala los requisitos y ejecuta `pytest` en cada `push` y `pull_request` mediante `.github/workflows/ci.yml`.
