import hashlib
import json
import os
from pathlib import Path

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient


def verificar_hash(contenido, esperado, nombre):
    obtenido = hashlib.sha256(contenido).hexdigest()
    if obtenido != esperado:
        raise ValueError(f"El archivo {nombre} no coincide con su SHA256.")


def main():
    base = Path(__file__).resolve().parent
    carpeta_modelo = base / "artefactos"
    carpeta_datos = base / "datos_prueba"
    carpeta_modelo.mkdir(exist_ok=True)
    carpeta_datos.mkdir(exist_ok=True)

    cuenta = os.getenv("STORAGE_ACCOUNT", "stsandramlopsfinal26")
    modelo_blob = os.getenv("MODEL_BLOB", "iris-v1.onnx")
    metadata_blob = os.getenv("METADATA_BLOB", "metadata-v1.json")
    datos_blob = os.getenv("TEST_DATA_BLOB", "iris_test.csv")

    credencial = DefaultAzureCredential()
    servicio = BlobServiceClient(
        account_url=f"https://{cuenta}.blob.core.windows.net",
        credential=credencial,
    )

    try:
        def descargar(contenedor, nombre):
            cliente = servicio.get_blob_client(
                container=contenedor,
                blob=nombre,
            )
            return cliente.download_blob().readall()

        metadata_bytes = descargar("modelos", metadata_blob)
        metadata = json.loads(metadata_bytes)

        modelo_bytes = descargar("modelos", modelo_blob)
        verificar_hash(
            modelo_bytes,
            metadata["sha256_modelo"],
            modelo_blob,
        )

        datos_bytes = descargar("datos-prueba", datos_blob)
        verificar_hash(
            datos_bytes,
            metadata["sha256_datos_prueba"],
            datos_blob,
        )

        # Nombres locales fijos para la aplicación y las pruebas.
        (carpeta_modelo / "modelo.onnx").write_bytes(modelo_bytes)
        (carpeta_modelo / "metadata.json").write_bytes(metadata_bytes)
        (carpeta_datos / "iris_test.csv").write_bytes(datos_bytes)

        print("Modelo descargado desde Azure:", modelo_blob)
        print("Versión:", metadata["version"])
        print("Datos de prueba descargados:", datos_blob)
        print("Integridad SHA256 verificada para modelo y datos.")
        print("Descarga completada correctamente.")
    finally:
        servicio.close()
        credencial.close()


if __name__ == "__main__":
    main()