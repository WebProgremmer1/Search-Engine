"""Basic postings-list operations (IIR chapters 1 and 2).

The full Boolean query language lives in boolean.py; these are the
building blocks it and the CLI use.
"""
import math


# docs that contain ALL query words (rarest list first, IIR 1.3)
def search_and(idx, query_words):
    if not query_words:
        return []
    lists = sorted((idx.index.get(w, []) for w in set(query_words)), key=len)
    result = lists[0]
    for postings in lists[1:]:
        result = intersect_with_skips(result, postings)
    return result


# docs that contain AT LEAST ONE query word
def search_or(idx, query_words):
    matches = set()
    for word in query_words:
        matches.update(idx.index.get(word, []))
    return sorted(matches)


### Skip pointers (IIR 2.3, Figure 2.10)
# A skip every sqrt(L) entries lets the merge jump over runs of docIDs
# that cannot match. Skips are computed on the fly here; a disk-based
# index would store them inside the postings list.
def intersect_with_skips(p1, p2):
    answer = []
    skip1 = max(1, int(math.sqrt(len(p1))))
    skip2 = max(1, int(math.sqrt(len(p2))))
    i = j = 0
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            answer.append(p1[i])
            i += 1
            j += 1
        elif p1[i] < p2[j]:
            # follow skips while they don't overshoot p2[j]
            if i % skip1 == 0 and i + skip1 < len(p1) and p1[i + skip1] <= p2[j]:
                while i % skip1 == 0 and i + skip1 < len(p1) and p1[i + skip1] <= p2[j]:
                    i += skip1
            else:
                i += 1
        else:
            if j % skip2 == 0 and j + skip2 < len(p2) and p2[j + skip2] <= p1[i]:
                while j % skip2 == 0 and j + skip2 < len(p2) and p2[j + skip2] <= p1[i]:
                    j += skip2
            else:
                j += 1
    return answer


### Phrase queries with a positional index (IIR 2.4.2)
# A doc matches if word k of the phrase occurs at position p + k for some p.
def phrase_search(idx, query_words):
    if not query_words:
        return []
    matches = []
    for docID in search_and(idx, query_words):
        starts = set(idx.positions[query_words[0]][docID])
        for offset, word in enumerate(query_words[1:], start=1):
            starts &= {p - offset for p in idx.positions[word][docID]}
            if not starts:
                break
        if starts:
            matches.append(docID)
    return matches


### Proximity queries: w1 /k w2 (IIR Figure 2.12, POSITIONALINTERSECT)
# Both words within k positions of each other, in either order.
def proximity_search(idx, word1, word2, k):
    matches = []
    for docID in search_and(idx, [word1, word2]):
        pp1 = idx.positions[word1][docID]
        pp2 = idx.positions[word2][docID]
        window = []   # positions of word2 close to the current word1 position
        j = 0
        found = False
        for pos1 in pp1:
            while j < len(pp2) and pp2[j] <= pos1 + k:
                window.append(pp2[j])
                j += 1
            window = [pos2 for pos2 in window if abs(pos2 - pos1) <= k]
            if any(pos2 != pos1 or word1 != word2 for pos2 in window):
                found = True
                break
        if found:
            matches.append(docID)
    return matches


# first line of the file that contains any query word, used as a preview
def first_matching_line(idx, filename, query_words):
    try:
        with (idx.docs_folder / filename).open("r", encoding="utf-8") as file:
            for line in file:
                if set(query_words).intersection(idx.analyze(line)):
                    return line.rstrip("\r\n")
    except OSError:
        return "Preview unavailable."
    return "No matching line found."
