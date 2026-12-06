import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


def main():
    base = Path(__file__).resolve().parent
    artefactos = base / "artefactos"
    datos_prueba = base / "datos_prueba"
    artefactos.mkdir(exist_ok=True)
    datos_prueba.mkdir(exist_ok=True)

    # Separar los datos antes del entrenamiento.
    iris = load_iris()
    X = iris.data.astype(np.float32)
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    # Entrenar únicamente con el conjunto de entrenamiento.
    modelo = LogisticRegression(max_iter=1000, random_state=42)
    modelo.fit(X_train, y_train)

    # Exportar el modelo: entrada de cuatro medidas por flor.
    modelo_onnx = convert_sklearn(
        modelo,
        initial_types=[("float_input", FloatTensorType([None, 4]))],
        target_opset=17,
        options={id(modelo): {"zipmap": False}},
    )
    onnx.checker.check_model(modelo_onnx)

    ruta_modelo = artefactos / "iris-v1.onnx"
    contenido_modelo = modelo_onnx.SerializeToString()
    ruta_modelo.write_bytes(contenido_modelo)

    # Verificar predicciones ejecutando el archivo ONNX.
    sesion = ort.InferenceSession(
        str(ruta_modelo),
        providers=["CPUExecutionProvider"],
    )
    entrada = sesion.get_inputs()[0].name
    salida = sesion.get_outputs()[0].name

    predicciones = sesion.run([salida], {entrada: X_test})[0]
    exactitud = float(accuracy_score(y_test, predicciones))

    np.testing.assert_array_equal(
        modelo.predict(X_test),
        predicciones,
        err_msg="Las predicciones de ONNX difieren de las originales.",
    )

    # Guardar solo los datos reservados para las pruebas del pipeline.
    ruta_datos = datos_prueba / "iris_test.csv"
    columnas = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "target",
    ]

    with ruta_datos.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(columnas)
        for medidas, etiqueta in zip(X_test, y_test):
            escritor.writerow(
                [float(valor) for valor in medidas] + [int(etiqueta)]
            )

    # Metadatos para identificar el modelo y su evaluación inicial.
    metadatos = {
        "version": "iris-v1",
        "modelo": "LogisticRegression",
        "entrada": entrada,
        "salida_etiqueta": salida,
        "variables": columnas[:-1],
        "unidad": "centimetros",
        "clases": {
            str(i): nombre
            for i, nombre in enumerate(iris.target_names.tolist())
        },
        "muestras_entrenamiento": len(X_train),
        "muestras_prueba": len(X_test),
        "exactitud_onnx": exactitud,
        "sha256_modelo": hashlib.sha256(contenido_modelo).hexdigest(),
        "sha256_datos_prueba": hashlib.sha256(
            ruta_datos.read_bytes()
        ).hexdigest(),
    }

    (artefactos / "metadata-v1.json").write_text(
        json.dumps(metadatos, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Modelo creado:", ruta_modelo)
    print("Datos de prueba:", ruta_datos)
    print("Muestras de entrenamiento:", len(X_train))
    print("Muestras de prueba:", len(X_test))
    print(f"Exactitud del modelo ONNX: {exactitud:.2%}")
    print("Conversión verificada: predicciones iguales a scikit-learn.")


if __name__ == "__main__":
    main()