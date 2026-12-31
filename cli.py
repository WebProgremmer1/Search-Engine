from pathlib import Path

from tokenizer import tokenize
from indexer import build_index, load_index, save_index
from ranking import SCORERS, rank
from search import search_and, phrase_search, first_matching_line


# Paths relative to this file, so the project works on any computer
# and from any working directory.
PROJECT_DIR = Path(__file__).parent
DOCS_FOLDER = PROJECT_DIR / "docs"
CACHE_PATH = PROJECT_DIR / "index.json"


def get_index():
    choice = input("Load or rebuild: ").strip().lower()

    if choice == "load":
        idx = load_index(CACHE_PATH, DOCS_FOLDER)
        if idx is not None:
            return idx
        print("No saved index found, rebuilding.")

    idx = build_index(DOCS_FOLDER)
    save_index(idx, CACHE_PATH)
    return idx


def main():
    idx = get_index()

    while True:
        user = input("Would you like to search one more ? (YES/NO)").strip().lower()
        if user in ["quit", "no"]:
            break

        request = input("Enter which word you are looking for: ").strip().lower()
        query_words = tokenize(request)

        mode = input("Search mode (AND / OR / PHRASE): ").strip().lower()
        if mode not in ["and", "or", "phrase"]:
            print("Enter AND, OR, or PHRASE.")
            continue

        # empty answer = BM25 (the best of the three)
        method = input("Ranking (COUNT / TFIDF / BM25) [BM25]: ").strip().lower() or "bm25"
        method = method.replace("-", "")  # accept "tf-idf" too
        if method not in SCORERS:
            print("Enter COUNT, TFIDF, or BM25.")
            continue

        results = rank(idx, query_words, method)

        # AND / PHRASE keep the ranking order but drop docs that don't qualify.
        # A set makes the "in" check fast.
        if mode == "and":
            matches = set(search_and(idx, query_words))
            results = [(docID, score) for docID, score in results if docID in matches]
        elif mode == "phrase":
            matches = set(phrase_search(idx, query_words))
            results = [(docID, score) for docID, score in results if docID in matches]

        if not results:
            print("No matches found.")
            continue

        query = set(query_words)
        for position, (docID, score) in enumerate(results, start=1):
            filename = idx.documents[docID]
            print(f"{position}. {filename} — score: {round(score, 3)}")

            if position <= 5:
                print(f"   {first_matching_line(idx, filename, query)}")


if __name__ == "__main__":
    main()
