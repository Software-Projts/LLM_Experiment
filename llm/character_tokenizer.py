def tokenize(text):
    return [
        {"text": character, "id": ord(character)}
        for character in text
    ]