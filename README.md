# Clasificador Iris: despliegue automático con MLOps

Aplicación web que clasifica flores Iris mediante un modelo ONNX. Incluye pruebas automáticas, construcción de imágenes Docker, despliegue en Azure Container Apps y almacenamiento persistente de predicciones en Azure Blob Storage.

## Aplicaciones desplegadas

| Entorno | Rama | Aplicación |
|---|---|---|
| DEV | `dev` | https://iris-sandra-dev.orangegrass-288aa5c9.brazilsouth.azurecontainerapps.io/ |
| PROD | `prod` | https://iris-sandra-prod.orangegrass-288aa5c9.brazilsouth.azurecontainerapps.io/ |

Las aplicaciones pueden tardar en responder después de un periodo sin actividad porque tienen un mínimo de cero réplicas.

## Arquitectura

```mermaid
flowchart TD
    A["Push a dev o prod"] --> B["Pruebas del modelo ONNX"]
    S["Azure Blob Storage: modelo y datos"] --> B
    B --> C["Construcción de imagen Docker"]
    S --> C
    C --> D["GitHub Container Registry"]
    D --> E["Azure Container Apps: DEV o PROD"]
    U["Usuario: cuatro medidas"] --> E
    E --> F["Azure Blob Storage: historial del entorno"]
```

El flujo utiliza la rama del cambio para seleccionar la aplicación y la identidad correspondientes. Si las pruebas fallan, se bloquean la construcción y el despliegue.

## Modelo y datos

Se utiliza regresión logística entrenada con el conjunto Iris de scikit-learn y exportada a ONNX.

- Versión del modelo: `iris-v1`.
- Clases: setosa, versicolor y virginica.
- Entrenamiento: 105 muestras.
- Prueba: 45 muestras reservadas antes del entrenamiento.
- División estratificada con `random_state=42`.
- Exactitud observada con ONNX: **93,33 %**.
- Umbral mínimo exigido por las pruebas: **90 %**.

El modelo recibe cuatro medidas en centímetros, en este orden:

1. Largo del sépalo.
2. Ancho del sépalo.
3. Largo del pétalo.
4. Ancho del pétalo.

La conversión verifica que las predicciones ONNX coincidan con las del modelo original sobre el conjunto de prueba.

El entrenamiento es una preparación inicial independiente. El pipeline utiliza el modelo publicado; no vuelve a entrenarlo en cada ejecución.

## Artefactos externos

Cuenta de almacenamiento: `stsandramlopsfinal26`.

| Contenedor | Archivo | Uso |
|---|---|---|
| `modelos` | `iris-v1.onnx` | Modelo publicado |
| `modelos` | `metadata-v1.json` | Versión, clases y hashes |
| `datos-prueba` | `iris_test.csv` | Evaluación del modelo |
| `predicciones` | `predicciones_dev.txt` | Historial de DEV |
| `predicciones` | `predicciones_prod.txt` | Historial de PROD |

El modelo ONNX y el CSV de prueba no están versionados en Git. El script de descarga comprueba sus hashes SHA-256 frente a los metadatos.

Después de descargarlos, se utilizan estas rutas locales:

- `artefactos/modelo.onnx`
- `artefactos/metadata.json`
- `datos_prueba/iris_test.csv`

La imagen Docker contiene el modelo y sus metadatos para ejecutar inferencia.

## Organización del repositorio

| Archivo | Responsabilidad |
|---|---|
| `preparar_modelo.py` | Entrenar, exportar y evaluar inicialmente el modelo |
| `descargar_artefactos.py` | Descargar artefactos externos y verificar hashes |
| `inferencia.py` | Validar entradas y ejecutar ONNX Runtime |
| `historial.py` | Añadir predicciones al historial del entorno |
| `app.py` | Interfaz web, API y endpoint de estado |
| `templates/index.html` | Formulario y presentación del resultado |
| `tests/test_modelo.py` | Prueba de entrada conocida y exactitud mínima |
| `Dockerfile` | Imagen de ejecución con Waitress y usuario sin privilegios |
| `requirements.txt` | Dependencias de ejecución |
| `requirements-modelo.txt` | Dependencias de preparación del modelo |
| `.github/workflows/pipeline.yml` | Pruebas, construcción y despliegue |
| `.gitignore` y `.dockerignore` | Exclusiones de Git y del contexto Docker |

## Pipeline de GitHub Actions

Se ejecuta automáticamente con cada push a `dev` o `prod`.

### 1. Test

Configura Python 3.12, instala dependencias, autentica con Azure y descarga el modelo y los datos externos.

Ejecuta dos pruebas:

- `[5.1, 3.5, 1.4, 0.2]` debe producir clase `0`, especie `setosa`.
- La exactitud sobre las 45 muestras debe ser mayor o igual a `0.90`.

### 2. Build

Solo se ejecuta si las pruebas pasan. Descarga y verifica los artefactos, construye la imagen y la publica en:

`ghcr.io/sandrajol/sandra-mlops-final`

Se generan etiquetas por rama y por combinación de rama y SHA del commit. El despliegue utiliza la etiqueta con el SHA para identificar el código desplegado.

### 3. Deploy

Solo se ejecuta si la imagen se publica correctamente.

| Rama | Container App | Identidad de ejecución |
|---|---|---|
| `dev` | `iris-sandra-dev` | `id-iris-dev` |
| `prod` | `iris-sandra-prod` | `id-iris-prod` |

Utiliza el entorno `env-sandra-mlops-final`, ubicado en Brazil South, con perfil Consumption, puerto interno 8080, 0,5 CPU, 1 GiB de memoria y entre cero y una réplica por aplicación.

Al finalizar consulta `/health`. Esta comprobación verifica la respuesta de la aplicación; el guardado en Blob Storage se valida mediante una predicción.

## Autenticación y permisos

GitHub Actions se conecta con Azure mediante OIDC y la identidad `id-github-mlops-final`, sin una contraseña de aplicación.

Secretos del repositorio:

- `AZURE_CLIENT_ID`
- `AZURE_TENANT_ID`
- `AZURE_SUBSCRIPTION_ID`

La identidad del pipeline tiene:

- `Contributor` en el grupo `rg-sandra-mlops-final`.
- `Storage Blob Data Reader` en la cuenta de almacenamiento.

Las credenciales federadas permiten las ramas `dev` y `prod`. Su campo `subject` debe coincidir exactamente con el enviado por GitHub, incluidos los identificadores numéricos de propietario y repositorio.

Las identidades de ejecución tienen `Storage Blob Data Contributor` en el contenedor `predicciones`. Ambas pueden acceder a ese contenedor; la aplicación separa los registros por nombre de archivo.

La imagen de GHCR es pública. Su publicación utiliza el `GITHUB_TOKEN` del flujo con permiso `packages: write` y acceso Write del repositorio al paquete.

## Ejecución local en Windows PowerShell

Requisitos: Python 3.12, Azure CLI y acceso autorizado a los contenedores de almacenamiento.

Desde la carpeta del proyecto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install pytest==9.2.0
az login
.\.venv\Scripts\python.exe descargar_artefactos.py
.\.venv\Scripts\python.exe -m pytest tests -v -s
```

Para iniciar la aplicación:

```powershell
$env:APP_ENV = "dev"
.\.venv\Scripts\python.exe app.py
```

Abrir http://127.0.0.1:5000/.

La cuenta local necesita permiso de lectura para descargar los artefactos y de escritura para guardar predicciones. Fuera de Azure, la aplicación puede utilizar la sesión de Azure CLI mediante `DefaultAzureCredential`.

## Ejecución con Docker

Primero descargar los artefactos y después construir:

```powershell
docker build -t iris-mlops:local .
docker run --rm --name iris-local -p 127.0.0.1:5001:8080 -e APP_ENV=dev iris-mlops:local
```

Consultar http://127.0.0.1:5001/health.

Este comando permite comprobar el arranque y la inferencia cargada. Para guardar predicciones desde un contenedor local se necesita configurar autenticación adicional; el contenedor no hereda automáticamente la sesión de Azure CLI del equipo.

En Azure Container Apps se utiliza la identidad administrada asignada a cada aplicación y su variable `AZURE_CLIENT_ID`.

## Endpoints

| Método | Ruta | Función |
|---|---|---|
| GET | `/` | Mostrar formulario |
| POST | `/` | Predecir y guardar desde el formulario |
| POST | `/predict` | Predecir y guardar mediante JSON |
| GET | `/health` | Consultar estado, entorno y versión del modelo |

Ejemplo de cuerpo para `/predict`:

```json
{
  "medidas": [5.1, 3.5, 1.4, 0.2]
}
```

Una respuesta exitosa incluye clase, especie, medidas, versión del modelo, entorno, fecha UTC e identificador.

## Historial persistente

Cada predicción guardada añade una línea JSON a un archivo TXT de tipo Append Blob. Los datos permanecen fuera del contenedor de la aplicación.

- DEV escribe en `predicciones_dev.txt`.
- PROD escribe en `predicciones_prod.txt`.

La aplicación confirma el éxito después de guardar el registro. Si Azure Storage devuelve un error, informa del fallo y responde con estado 503.

Para listar los historiales:

```powershell
az storage blob list --account-name stsandramlopsfinal26 --container-name predicciones --auth-mode login --query "[].{Archivo:name,Bytes:properties.contentLength}" --output table
```

## Flujo de promoción

1. Modificar y guardar código en `dev`.
2. Esperar las pruebas, la construcción y el despliegue.
3. Validar el cambio en la aplicación DEV.
4. Crear un pull request con base `prod` y compare `dev`.
5. Fusionarlo para iniciar el flujo de PROD.
6. Validar la aplicación PROD.

Se comprobó este recorrido cambiando el título a “Clasificador de flores Iris — actualización 2”: primero apareció en DEV y después en PROD tras la promoción.

## Validaciones realizadas

- Dos pruebas del modelo aprobadas.
- Exactitud ONNX de 93,33 %, superior al mínimo del 90 %.
- Publicación de imágenes en GHCR.
- Despliegues y actualizaciones en DEV y PROD.
- Predicción Setosa y guardado desde ambas aplicaciones.
- Existencia de dos historiales independientes.
- Coincidencia entre los identificadores de la interfaz y los registros descargados.

## Incidencias y límites

Durante la creación inicial se presentó el error de Azure `500: managed identity bootstrap failed`. Para PROD se resolvió creando primero la aplicación, asignando después su identidad administrada y reejecutando el despliegue. Las actualizaciones posteriores se comprobaron mediante GitHub Actions. La causa interna del error no quedó determinada.

La infraestructura, los contenedores, las identidades y sus permisos requieren preparación previa. El pipeline automatiza la entrega de la aplicación sobre esos recursos.

Es una demostración académica con Iris. La exactitud corresponde a un conjunto pequeño de prueba y no garantiza resultados para medidas diferentes de las representadas en los datos de entrenamiento.

Los endpoints de inferencia son públicos. El historial no implementa una garantía de escritura exactamente una vez ante reintentos.

El mínimo de cero réplicas reduce el uso durante la inactividad, pero no garantiza coste cero. La disponibilidad depende de los recursos y del crédito de Azure.
