import re


### make a string lowercase, no symbols and split
def tokenize(text):
    lowered_text = text.lower()
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', lowered_text)
    return cleaned.split()
