import json
import numpy as np
from collections import Counter
from llm.nurel_network import Layer
from llm.character_tokenizer import tokenize
# from nurel_network import Layer
# from character_tokenizer import tokenize

text_to_ids = {}
ids_to_text = {}
merge_rules = []
text_merge_rules = []

def _compressed_tokens(text, training=False):
    encoded = []
    text_encoded = []

    for token in tokenize(text):
        token_text = token["text"]

        if token_text not in  text_to_ids:
            if not training:
                raise KeyError("Cannot enbed tokens while not in training mode.")
            
            token_id = len( text_to_ids)
            text_to_ids[token_text] = token_id
            ids_to_text[token_id] = token_text
        else:
            token_id = text_to_ids[token_text]

        encoded.append(token_id)
        text_encoded.append(token_text)

    for (a, b), merge_id in merge_rules:
        i = 0
        while i < len(encoded) - 1:
            if(encoded[i], encoded[i + 1]) == (a, b):
                encoded[i:i + 2] = [merge_id]
            else:
                i += 1

    text_encoded = [ids_to_text[token_id] for token_id in encoded]

    return encoded, text_encoded


def encode(text):
    print("--------------ENCODING CALL------------------")
    encoded, text_encoded = _compressed_tokens(text, training=False)
    return encoded, text_encoded, merge_rules


def decode(tokens):
    return "".join(ids_to_text[token_id] for token_id in tokens)


def compressed_tokens(tokens, text_tokens):
    token = tokens
    text_token = text_tokens
    result = []
    text_token_result = []
    counts = Counter(
        (left_id, right_id)
        for left_id, right_id, left_text, right_text in zip(
            token, token[1:], text_token, text_token[1:]
        )
        if not any(
            char.isspace() or char in ".,!\'\""
            for char in left_text + right_text
        )
    )

    if not counts:
        return token, text_token, None, None

    pair, count = counts.most_common(1)[0]
    if count < 2:
        print("No pair occurs more than twice")
        return token, text_token, None

    print(f"Most common pair: {pair} with count: {count}")

    new_id = max( ids_to_text, default=-1) + 1
    ids_to_text[new_id] = (
        ids_to_text[pair[0]] + ids_to_text[pair[1]]
    )
    text_to_ids[ids_to_text[pair[0]] + ids_to_text[pair[1]]] = (new_id)

    i = 0
    while i < len(token):
        a = token[i]
        text_a = text_token[i]
        if i + 1 >= len(token):
            result.append(a)
            text_token_result.append(text_a)
            break
        b = token[i + 1]
        text_b = text_token[i + 1]

        if (a, b) == pair:
            result.append(new_id)
            text_token_result.append(text_a + text_b)
            i += 2
        else:
            result.append(a)
            text_token_result.append(text_a)
            i += 1

    return result, text_token_result, (pair, new_id)


def predict(batch, layers):
    result = batch
    for layer in layers:
        result = layer.forward_pass(result)
    return result


def tokenize_text(text):
    if text is None or text == "":
        raise ValueError("Input cannot be be \"None\" or empty!")
    assigned_ids, text_encoded = _compressed_tokens(text, training=True)
    print("New encoding!: ", assigned_ids)
    while True:
        original_encoded = assigned_ids
        assigned_ids, text_encoded, merge_rule = compressed_tokens(assigned_ids, text_encoded)
        if merge_rule is not None:
            merge_rules.append(merge_rule)
        if assigned_ids == original_encoded:
            print("Text tokenized!")
            break

    print(assigned_ids)
    print(text_encoded)

    return assigned_ids, text_encoded


def train_model(assigned_ids, text_encoded, layers, vocabulary, model_token_ids, model_prefix="model"):

    encoded = [model_token_ids[token] for token in text_encoded]
    tokens = [
        {"text": token, "id": token_id}
        for token, token_id in zip(text_encoded, assigned_ids)
    ]
    vocab_size = len(vocabulary)

    if len(encoded) < 3:
        return tokens, []

    inputs = []
    targets = []

    for i in range(1, len(encoded) - 1):
        context_ids = encoded[i - 1:i + 1]

        # One-hot-encode
        context = np.eye(vocab_size)[context_ids].reshape(-1)

        inputs.append(context)
        targets.append(np.eye(vocab_size)[encoded[i + 1]])

    x = np.array(inputs)
    y = np.array(targets)



    for _ in range(1000):
        predictions = predict(x, layers)
        gradient = (predictions - y) / len(x)

        output = layers[-1]
        d_w = gradient.T @ output.inputs
        d_b = np.sum(gradient, axis=0, keepdims=True).T
        gradient = gradient @ output.W
        output.W -= 0.1 * d_w
        output.B -= 0.1 * d_b

        for layer in reversed(layers[:-1]):
            gradient = layer.backward_pass(gradient)

    predictions = predict(x, layers)
    results = []
    for i, predicted in enumerate(predictions):
        predicted_id = int(predicted.argmax())
        results.append({
            "context": text_encoded[i:i + 2],
            "predicted": vocabulary[predicted_id],
            "expected": text_encoded[i + 2],
            "confidence": float(predicted[predicted_id])
        })
        
    return tokens, results


def save_model(layers, model_token_ids, model_prefix="model"):
    metadate = {
        "text_to_ids": text_to_ids,
        "merge_rules": merge_rules,
        "model_token_ids": model_token_ids,
        "activations": [
            layer.activation.__class__.__name__.lower()
            for layer in layers
        ]
    }

    with open(f"{model_prefix}.json", "w", encoding="utf-8") as file:
        json.dump(metadate, file, ensure_ascii=False, indent="z")

    arrays = {}
    for i, layer in enumerate(layers):
        arrays[f"W{i}"] = layer.W
        arrays[f"B{i}"] = layer.B

    np.savez(f"{model_prefix}_weights.npz", **arrays)


def load_model(model_prefix="model"):
    with open(f"{model_prefix}.json", encoding="utf-8") as file:
        metadata = json.load(file)

    text_to_ids.clear()
    text_to_ids.update(metadata["text_to_ids"])

    ids_to_text.clear()
    ids_to_text.update({
        token_id: text
        for text, token_id in text_to_ids.items()
    })

    merge_rules[:] = [
        (tuple(pair), token_id)
        for pair, token_id in metadata["merge_rules"]
    ]

    layers = []
    with np.load(f"{model_prefix}_weights.npz", allow_pickle=False) as arrays:
        for i, activation in enumerate(metadata["activations"]):
            weights = arrays[f"W{i}"]
            biases = arrays[f"W{i}"]

            size, prev_size = weights.shape()
            layer = Layer(size, prev_size, activation)
            layer.W = weights.copy()
            layer.B = biases.copy()

    return layers, metadata


def create_model(vocab_size):
    np.random.seed(0)
    layers = [
        Layer(32, 2 * vocab_size, "relu"),
        Layer(vocab_size, 32, "softmax")
    ]
    return layers