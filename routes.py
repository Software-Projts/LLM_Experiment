from flask import Blueprint, render_template, request, url_for
import numpy as np
# import nurel-network.py
import llm.nurel_network as nurel_network
import llm.tokenization as tokenization

routes = Blueprint("routes", __name__)


@routes.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template("index.html", trained=False)

    outputs, final_loss = nurel_network.test_network()
    predictions = []
    for inputs, probabilities, target in zip(
        nurel_network.X_OR_INPUT,
        outputs,
        nurel_network.X_OR_OUTPUT,
    ):
        predicted_class = int(np.argmax(probabilities))
        target_class = int(np.argmax(target))
        predictions.append({
            "input": [int(value) for value in inputs],
            "expected_values": [int(value) for value in target],
            "predicted_class": predicted_class,
            "target_class": target_class,
        })

    return render_template(
        "index.html",
        trained=True,
        predictions=predictions,
        final_loss=float(final_loss),
        all_correct=all(
            item["predicted_class"] == item["target_class"]
            for item in predictions
        ),
    )


@routes.route("/tokenization", methods=["GET", "POST"])
def tokenization_page():
    input_text = ""
    tokens = []
    model_predictions = []
    submitted = request.method == "POST"

    if submitted:
        input_text = request.form.get("text", "")
        tokens, model_predictions = tokenization.train_model(input_text)

    return render_template(
        "tokenization.html",
        input_text=input_text,
        tokens=tokens,
        model_predictions=model_predictions,
        submitted=submitted,
    )
