import os

from azure.core.exceptions import AzureError
from flask import Flask, jsonify, render_template, request

from historial import guardar_prediccion
from inferencia import ClasificadorIris


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    entorno = os.getenv("APP_ENV", "dev")
    if entorno not in {"dev", "prod"}:
        raise ValueError("APP_ENV debe ser dev o prod.")

    modelo = ClasificadorIris()

    campos = [
        ("sepal_length", "Largo del sépalo"),
        ("sepal_width", "Ancho del sépalo"),
        ("petal_length", "Largo del pétalo"),
        ("petal_width", "Ancho del pétalo"),
    ]

    @app.route("/", methods=["GET", "POST"])
    def inicio():
        resultado = None
        error = None
        estado = 200

        if request.method == "POST":
            medidas = [
                request.form.get(nombre, "")
                for nombre, _ in campos
            ]

            try:
                prediccion = modelo.predecir(medidas)
            except ValueError as exc:
                error = str(exc)
                estado = 400
            else:
                try:
                    resultado = guardar_prediccion(prediccion)
                except AzureError:
                    app.logger.exception("Error al guardar la predicción.")
                    error = (
                        "No se pudo confirmar el registro en Azure. "
                        "Inténtalo nuevamente más tarde."
                    )
                    estado = 503

        return render_template(
            "index.html",
            campos=campos,
            entorno=entorno,
            version=modelo.version,
            resultado=resultado,
            error=error,
            valores=request.form,
        ), estado

    @app.post("/predict")
    def predecir_api():
        datos = request.get_json(silent=True)
        if not isinstance(datos, dict):
            return jsonify(error="Debes enviar un objeto JSON."), 400

        try:
            prediccion = modelo.predecir(datos.get("medidas"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        try:
            registro = guardar_prediccion(prediccion)
        except AzureError:
            app.logger.exception("Error al guardar la predicción.")
            return jsonify(
                error="No se pudo confirmar el registro en Azure."
            ), 503

        return jsonify(registro)

    @app.get("/health")
    def salud():
        return jsonify(
            estado="ok",
            entorno=entorno,
            modelo_version=modelo.version,
        )

    return app


if __name__ == "__main__":
    create_app().run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )