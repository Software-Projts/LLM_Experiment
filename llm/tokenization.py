import numpy as np
from collections import Counter
from llm.nurel_network import Layer
from llm.character_tokenizer import tokenize
# from nurel_network import Layer
# from character_tokenizer import tokenize

text_to_ids = {}
ids_to_text = {}


def _compressed_tokens(text):
    encoded = []
    text_encoded = []
    temp_text_to_ids = {}
    temp_ids_to_text = {}
    merge_rules = []

    for token in tokenize(text):
        token_text = token["text"]

        if token_text not in temp_text_to_ids:
            token_id = len(temp_text_to_ids)
            temp_text_to_ids[token_text] = token_id
            temp_ids_to_text[token_id] = token_text
        else:
            token_id = temp_text_to_ids[token_text]

        encoded.append(token_id)
        text_encoded.append(token_text)

    while True:
        original_encoded = encoded
        encoded, text_encoded, merge_rule = compressed_tokens(
            encoded,
            text_encoded,
            temp_ids_to_text,
        )
        if merge_rule is not None:
            merge_rules.append(merge_rule)
        if encoded == original_encoded:
            break

    return text_encoded, merge_rules

def compressed_tokens(tokens, text_tokens, temp_ids_to_text):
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
            char.isspace() or char in ".,!'"
            for char in left_text + right_text
        )
    )

    if not counts:
        return token, text_token, None

    pair, count = counts.most_common(1)[0]
    if count < 2:
        print("No pair occurs more than twice")
        return token, text_token, None

    print(f"Most common pair: {pair} with count: {count}")
    i = 0
    new_id = max(temp_ids_to_text, default=-1) + 1
    temp_ids_to_text[new_id] = (
        temp_ids_to_text[pair[0]] + temp_ids_to_text[pair[1]]
    )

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


def train_model(text):
    text_encoded, _ = _compressed_tokens(text)
    vocabulary = list(dict.fromkeys(text_encoded))
    token_ids = {token: i for i, token in enumerate(vocabulary)}
    encoded = [token_ids[token] for token in text_encoded]
    tokens = [
        {"text": token, "id": token_id}
        for token, token_id in zip(text_encoded, encoded)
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

    np.random.seed(0)
    layers = [
        Layer(16, 2 * vocab_size, layer="relu"),
        Layer(vocab_size, 16, layer="softmax")
    ]

    for _ in range(10000):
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