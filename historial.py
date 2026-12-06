import json
import os
from datetime import datetime, timezone
from uuid import uuid4

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings


def guardar_prediccion(resultado):
    entorno = os.getenv("APP_ENV", "dev")
    if entorno not in {"dev", "prod"}:
        raise ValueError("APP_ENV debe ser dev o prod.")

    cuenta = os.getenv("STORAGE_ACCOUNT", "stsandramlopsfinal26")
    nombre_archivo = f"predicciones_{entorno}.txt"

    registro = {
        **resultado,
        "id": str(uuid4()),
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "entorno": entorno,
    }

    linea = (
        json.dumps(registro, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")

    credencial = DefaultAzureCredential()
    servicio = BlobServiceClient(
        account_url=f"https://{cuenta}.blob.core.windows.net",
        credential=credencial,
    )

    try:
        blob = servicio.get_blob_client(
            container="predicciones",
            blob=nombre_archivo,
        )

        # Si no existe, lo crea. Si existe, añade la nueva línea.
        blob.upload_blob(
            data=linea,
            blob_type="AppendBlob",
            overwrite=False,
            content_settings=ContentSettings(
                content_type="text/plain; charset=utf-8"
            ),
        )
        return registro
    finally:
        servicio.close()
        credencial.close()


if __name__ == "__main__":
    from inferencia import ClasificadorIris

    modelo = ClasificadorIris()
    resultado = modelo.predecir([5.1, 3.5, 1.4, 0.2])
    registro = guardar_prediccion(resultado)
    print("Predicción guardada en Azure.")
    print("Archivo:", f"predicciones_{registro['entorno']}.txt")
    print("Identificador:", registro["id"])
    