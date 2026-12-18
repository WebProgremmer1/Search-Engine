from tokenizer import tokenize


# docs that contain ALL query words
def search_and(idx, query_words):
    if not query_words:
        return []

    # in case the word is missing, get() gives an empty list
    candidates = idx.index.get(query_words[0], [])

    # keep only candidates that also contain each next word
    for word in query_words[1:]:
        word_docs = idx.index.get(word, [])
        candidates = [docID for docID in candidates if docID in word_docs]

    return candidates


# docs that contain AT LEAST ONE query word
def search_or(idx, query_words):
    matches = set()
    for word in query_words:
        matches.update(idx.index.get(word, []))
    return sorted(matches)


# Exact phrase search. Use AND to find candidate files,
# then check whether the query words appear next to each other in order.
def phrase_search(idx, query_words):
    if not query_words:
        return []

    matches = []
    query_length = len(query_words)

    for docID in search_and(idx, query_words):
        file_path = idx.docs_folder / idx.documents[docID]
        document_words = tokenize(file_path.read_text(encoding="utf-8"))

        for i in range(len(document_words) - query_length + 1):
            if document_words[i:i + query_length] == query_words:
                matches.append(docID)
                break

    return matches


# first line of the file that contains any query word, used as a preview
def first_matching_line(idx, filename, query_words):
    try:
        with (idx.docs_folder / filename).open("r", encoding="utf-8") as file:
            for line in file:
                if query_words.intersection(tokenize(line)):
                    return line.rstrip("\r\n")
    except OSError:
        return "Preview unavailable."

    return "No matching line found."
