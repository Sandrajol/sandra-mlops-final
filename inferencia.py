import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort


class ClasificadorIris:
    def __init__(self):
        carpeta = Path(__file__).resolve().parent / "artefactos"
        contenido = (carpeta / "modelo.onnx").read_bytes()
        self.metadata = json.loads(
            (carpeta / "metadata.json").read_text(encoding="utf-8")
        )

        # Comprobar el archivo antes de cargarlo.
        obtenido = hashlib.sha256(contenido).hexdigest()
        if obtenido != self.metadata["sha256_modelo"]:
            raise ValueError("El modelo no coincide con sus metadatos.")

        self.sesion = ort.InferenceSession(
            contenido,
            providers=["CPUExecutionProvider"],
        )
        self.entrada = self.sesion.get_inputs()[0].name
        self.salida = self.metadata["salida_etiqueta"]
        self.version = self.metadata["version"]

    def predecir(self, medidas):
        if not isinstance(medidas, (list, tuple)) or len(medidas) != 4:
            raise ValueError("Debes proporcionar exactamente cuatro medidas.")

        valores = []
        for medida in medidas:
            if isinstance(medida, bool):
                raise ValueError("Las medidas deben ser números positivos.")

            try:
                valor = float(medida)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("Las medidas deben ser números positivos.")

            if not math.isfinite(valor) or valor <= 0:
                raise ValueError("Las medidas deben ser finitas y mayores que cero.")

            if valor > np.finfo(np.float32).max:
                raise ValueError("Una medida supera el rango numérico permitido.")

            valores.append(valor)

        entrada = np.array([valores], dtype=np.float32)
        if not np.isfinite(entrada).all() or (entrada <= 0).any():
            raise ValueError("Las medidas no se pueden representar correctamente.")

        etiqueta = int(
            self.sesion.run(
                [self.salida],
                {self.entrada: entrada},
            )[0][0]
        )

        return {
            "clase": etiqueta,
            "especie": self.metadata["clases"][str(etiqueta)],
            "modelo_version": self.version,
            "medidas_cm": valores,
        }


if __name__ == "__main__":
    clasificador = ClasificadorIris()
    resultado = clasificador.predecir([5.1, 3.5, 1.4, 0.2])
    print(json.dumps(resultado, indent=2, ensure_ascii=False))