import unicodedata


def text_quality(text):
    chars = [char for char in text if not char.isspace()]
    if not chars:
        return 0.0
    bad = sum(char == "\ufffd" or unicodedata.category(char) in {"Cc", "Co", "Cs"}
              for char in chars)
    return 1 - bad / len(chars)
