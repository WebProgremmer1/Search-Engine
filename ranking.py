import math


### RANKING
# Each function scores ONE query word in ONE document.
# The document's final score is the sum over all query words.

# COUNT: raw number of times the word appears (the old method).
# Problem: common words ("a", "is") count as much as rare ones,
# and long documents win just because they have more words.
def count_score(idx, word, docID, count):
    return count


# TF-IDF = term frequency x inverse document frequency.
#   tf  = 1 + log(count)   -> the 2nd occurrence matters less than the 1st
#   idf = log(N / df)      -> df = number of docs containing the word;
#                             a word in every doc gets idf = log(1) = 0
# Still ignores document length, so long documents keep an advantage.
def tfidf_score(idx, word, docID, count):
    document_frequency = len(idx.term_counts[word])
    tf = 1 + math.log(count)
    idf = math.log(idx.total_docs / document_frequency)
    return tf * idf


# BM25: the standard ranking function (used by Lucene, Elasticsearch).
#   k1 controls tf saturation: after a few occurrences extra ones add little.
#   b  controls length normalization: 0 = ignore length, 1 = full penalty.
#   idf here never goes negative (the "+ 1" inside the log).
K1 = 1.5
B = 0.75

def bm25_score(idx, word, docID, count):
    document_frequency = len(idx.term_counts[word])
    idf = math.log(1 + (idx.total_docs - document_frequency + 0.5) / (document_frequency + 0.5))

    length_ratio = idx.doc_lengths[docID] / idx.avg_doc_length  # >1 means longer than average
    tf_part = (count * (K1 + 1)) / (count + K1 * (1 - B + B * length_ratio))
    return idf * tf_part


SCORERS = {
    "count": count_score,
    "tfidf": tfidf_score,
    "bm25": bm25_score,
}


# finds every document that contains at least one query word,
# then ranks those documents using the chosen scoring method.
# Returns a list of (docID, score), best first.
def rank(idx, query_words, method="bm25"):
    score_word = SCORERS[method]
    scores = {}

    for word in set(query_words):
        for docID, count in idx.term_counts.get(word, {}).items():
            scores[docID] = scores.get(docID, 0) + score_word(idx, word, docID, count)

    # sort by highest score first (negative trick), ties broken by smaller docID
    ranked_ids = sorted(scores, key=lambda docID: (-scores[docID], docID))
    return [(docID, scores[docID]) for docID in ranked_ids]
