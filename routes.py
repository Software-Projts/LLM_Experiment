from flask import Blueprint, render_template, request, url_for
import numpy as np
# import nurel-network.py
import llm.nurel_network as nurel_network
import llm.tokenization as tokenization
from datasets import load_dataset

routes = Blueprint("routes", __name__)


@routes.route("/", methods=["GET", "POST"])
def home():
    print("/home accessed")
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
    print("/tokenization accessed!")
    tokens = []
    model_predictions = []
    submitted = True

    dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    stories = list(dataset.take(100))
    text = "\n\n".join(row["text"] for row in stories)

    assigned_ids, text_encoded = tokenization.tokenize_text(text)
    vocabulary = list(dict.fromkeys(text_encoded))
    model_token_ids = {token: i for i, token in enumerate(vocabulary)}
    layers = tokenization.create_model(len(vocabulary))

    tokens, model_predictions = train_in_batches(
        text, layers, vocabulary, model_token_ids
    )

    return render_template(
        "tokenization.html",
        tokens=tokens,
        model_predictions=model_predictions,
        submitted=submitted,
    )


def train_in_batches(message, layers, vocabulary, model_id_tokens):
    token_ids, pieces, _ = tokenization.encode(message)

    batch_size = 64

    tokens = [
        {"text": piece, "id": token_id}
        for token_id, piece in zip(token_ids, pieces)
    ]
    results = []

    print("Starting batches....")
    print(f"Total number of tokens: {len(token_ids)}")
    print(f"Total number of batches: {(len(token_ids) - 2 + batch_size - 1) // batch_size}")
    loop_counter = 0
    for start in range(0, len(token_ids) - 2, batch_size):
        # Overflow of 2 tokens so context is carried over
        batch_ids = token_ids[start:start + batch_size + 2]
        batch_pieces = pieces[start:start + batch_size + 2]

        _, predictions = tokenization.train_model(
            batch_ids, batch_pieces, layers,
            vocabulary, model_id_tokens, model_prefix="First_model"
        )

        results.extend(predictions)
        loop_counter += 1
        print(f"Finished batch {loop_counter} starting at index {start}")
    tokenization.save_model(layers, model_id_tokens, model_prefix="First_model")
    return tokens, results
