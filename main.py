from pathlib import Path
import re
import json
import math


### make a string lowercase, no symbols and split
def tokenize(text):
    lowered_text = text.lower()
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', lowered_text)
    return cleaned.split()

# inverted index 


# form as how many words and which indexes mentioned
def inverted_index(modified_request, docID):
    
    for word in modified_request:
        if word not in index:
            index[word] = []

        if docID not in index[word]:
            index[word].append(docID)   

        # how many times it appers in document
        count_for_word = term_counts.setdefault(word, {})
        count_for_word[docID] = count_for_word.get(docID, 0) + 1



folder_path = Path(
    "/Users/artem/Desktop/Search Engine/pa1-skeleton/search"
)
cache_path = Path("index.json")
choice = input("Load or rebuild: ").strip().lower()

data = {}

if choice == "load" and cache_path.exists():
    with open("index.json", "r", encoding="utf-8") as file:
        data = json.load(file)

if "term_counts" in data:
    index = data["index"]

###
    documents = {
        int(docID): filename for docID, filename in data["documents"].items()
    }
    term_counts = {
        word: {int(docID): count for docID, count in counts.items()}
        for word, counts in data["term_counts"].items()
    }

###

else:
    index = {}
    documents = {}
    term_counts = {}
    
    for docID, file_path in enumerate(sorted(folder_path.glob("*.txt"))):
        documents[docID] = file_path.name # match every id with name
        inverted_index(tokenize(file_path.read_text(encoding="utf-8")), docID)
        


    with open("index.json", "w", encoding="utf-8") as file:
        json.dump(
            {"index" : index, 
             "documents" : documents, 
             "term_counts" : term_counts }, 
             file,
             indent=4)


# Corpus statistics needed for TF-IDF and BM25.
# doc_lengths: how many words each document has (sum of all its term counts).
# We compute it from term_counts, so index.json does not need a new field.
doc_lengths = {docID: 0 for docID in documents}
for counts in term_counts.values():
    for docID, count in counts.items():
        doc_lengths[docID] += count

total_docs = len(documents)                                  # N
avg_doc_length = sum(doc_lengths.values()) / total_docs if total_docs else 0



def search_and(modified_request):
    if not modified_request:
        return []

    # in case the word is missing
    # get the document id 
    candidates = index.get(modified_request[0], [])

    # start from 1 cuz candidates start with 0
    for word in modified_request[1:]:
        matches = []
        for docID in candidates:
            if docID in index.get(word, []):
                matches.append(docID)
        candidates = matches

    return candidates


def search_or(modified_request):

    matches = []
    
    for word in modified_request:
        for docID in index.get(word, []):
            if docID not in matches:
                matches.append(docID)

    return sorted(matches)


### RANKING
# Each function scores ONE query word in ONE document.
# The document's final score is the sum over all query words.

# COUNT: raw number of times the word appears (the old method).
# Problem: common words ("a", "is") count as much as rare ones,
# and long documents win just because they have more words.
def count_score(word, docID, count):
    return count


# TF-IDF = term frequency x inverse document frequency.
#   tf  = 1 + log(count)   -> the 2nd occurrence matters less than the 1st
#   idf = log(N / df)      -> df = number of docs containing the word;
#                             a word in every doc gets idf = log(1) = 0
# Still ignores document length, so long documents keep an advantage.
def tfidf_score(word, docID, count):
    document_frequency = len(term_counts[word])
    tf = 1 + math.log(count)
    idf = math.log(total_docs / document_frequency)
    return tf * idf


# BM25: the standard ranking function (used by Lucene, Elasticsearch).
#   k1 controls tf saturation: after a few occurrences extra ones add little.
#   b  controls length normalization: 0 = ignore length, 1 = full penalty.
#   idf here never goes negative (the "+ 1" inside the log).
K1 = 1.5
B = 0.75

def bm25_score(word, docID, count):
    document_frequency = len(term_counts[word])
    idf = math.log(1 + (total_docs - document_frequency + 0.5) / (document_frequency + 0.5))

    length_ratio = doc_lengths[docID] / avg_doc_length   # >1 means longer than average
    tf_part = (count * (K1 + 1)) / (count + K1 * (1 - B + B * length_ratio))
    return idf * tf_part


SCORERS = {
    "count": count_score,
    "tfidf": tfidf_score,
    "bm25": bm25_score,
}


# finds every document that contains at least one query word,
# then ranks those documents using the chosen scoring method.
def search_or_ranked(modified_request, method="bm25"):
    score_word = SCORERS[method]
    scores = {}

    for word in set(modified_request):
        for docID, count in term_counts.get(word, {}).items():
            scores[docID] = scores.get(docID, 0) + score_word(word, docID, count)

    # we use tricl to sort from smallest to largest by using def of negative numbers
    ranked_ids =  sorted(scores, key=lambda docID: (-scores[docID], docID))
    return [(docID, scores[docID]) for docID in ranked_ids]





#Exact phrase search. Add a PHRASE mode. Use AND to find candidate files, 
# then check whether the query words appear next to each other in order.

def phrase_search(modified_request):
    if not modified_request:
        return []
    
    matches = []
    query_length = len(modified_request)

    for docID in search_and(modified_request):
        file_path = folder_path / documents[docID]
        document_words = tokenize(file_path.read_text(encoding="utf-8"))

        for i in range(len(document_words) - query_length + 1):
            matched_words = 0

            # search and make sure user  are equal to 
            for j in range(query_length):
                if document_words[i + j] != modified_request[j]:
                    break
                matched_words += 1

            # keep the loop going until no elements
            if matched_words == query_length:
                matches.append(docID)
                break
    return matches


### AND OR. block 


def first_matching_line(filename, query_words):
    try:
        with (folder_path / filename).open("r", encoding="utf-8") as file:
            for line in file:
                if query_words.intersection(tokenize(line)):
                    return line.rstrip("\r\n")
    except OSError:
        return "Preview unavailable."

    return "No matching line found."

while True:
    user = input("Would you like to search one more ? (YES/NO)").strip().lower()
    if user in ["quit", "no"]: 
        break

    
    request = input("Enter which word you are looking for: ").strip().lower()
    modified_request = tokenize(request)
    and_or = input("Search mode (AND / OR / PHRASE): ").strip().lower()

    if and_or not in ["and", "or", "phrase"]:
        print("Enter AND, OR, or PHRASE.")
        continue

    # empty answer = BM25 (the best of the three)
    method = input("Ranking (COUNT / TFIDF / BM25) [BM25]: ").strip().lower() or "bm25"
    method = method.replace("-", "")   # accept "tf-idf" too
    if method not in SCORERS:
        print("Enter COUNT, TFIDF, or BM25.")
        continue

    # make sure user enter correctly

    results = search_or_ranked(modified_request, method)


    # we implement set to save some time not to go thorugh the same IDs 
    if and_or == "and":
        matches = set(search_and(modified_request))
        results = [(docID, score) for docID, score in results if docID in matches]

    elif and_or == "phrase":
        matches = set(phrase_search(modified_request))
        results = [(docID, score) for docID, score in results if docID in matches]

    if not results:
        print("No matches found.")
        continue    

    query = set(modified_request)

    for rank, (docID, score) in enumerate(results, start=1):
        filename = documents[docID]
        print(f"{rank}. {filename} — score: {round(score, 3)}")

        if rank <= 5:
            print(f"   {first_matching_line(filename, query)}")