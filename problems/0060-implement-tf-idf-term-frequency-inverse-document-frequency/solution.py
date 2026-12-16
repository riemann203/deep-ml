from collections import Counter
from math import log

def compute_tf_idf(corpus, query):
    """
    Compute TF-IDF scores for a query against a corpus of documents.
    
    :param corpus: List of documents, where each document is a list of words
    :param query: List of words in the query
    :return: List of lists containing TF-IDF scores for the query words in each document
    """
    if not corpus:
        return []
    if not query:
        return [[] for _ in corpus]

    terms = set(query)
    df = Counter()
    scores = []

    for doc in corpus:
        counts = Counter(word for word in doc if word in terms)
        df.update(counts.keys())

        length = len(doc) or 1
        scores.append([counts[word] / length for word in query])

    n = len(corpus)
    idf = [1 + log((n + 1) / (df[word] + 1)) for word in query]

    for row in scores:
        for i, weight in enumerate(idf):
            row[i] = round(row[i] * weight, 5)

    return scores