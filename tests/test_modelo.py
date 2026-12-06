import csv
from pathlib import Path

import pytest

from inferencia import ClasificadorIris


@pytest.fixture(scope="module")
def modelo():
    return ClasificadorIris()


def test_prediccion_con_entrada_definida(modelo):
    resultado = modelo.predecir([5.1, 3.5, 1.4, 0.2])

    assert resultado["clase"] == 0
    assert resultado["especie"] == "setosa"
    assert resultado["modelo_version"] == modelo.version


def test_exactitud_minima(modelo):
    ruta = (
        Path(__file__).resolve().parents[1]
        / "datos_prueba"
        / "iris_test.csv"
    )
    assert ruta.is_file(), "Primero descarga los datos desde Azure."

    with ruta.open(newline="", encoding="utf-8") as archivo:
        registros = list(csv.DictReader(archivo))

    assert len(registros) == 45, "Se esperaban 45 muestras de prueba."

    variables = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]

    aciertos = 0
    for registro in registros:
        medidas = [float(registro[nombre]) for nombre in variables]
        esperado = int(registro["target"])
        obtenido = modelo.predecir(medidas)["clase"]
        aciertos += obtenido == esperado

    exactitud = aciertos / len(registros)
    print(f"\nExactitud ONNX: {exactitud:.2%}")

    # Criterio fijo para esta demostración académica.
    assert exactitud >= 0.90, (
        f"Exactitud insuficiente: {exactitud:.2%}; mínimo requerido: 90%."
    )