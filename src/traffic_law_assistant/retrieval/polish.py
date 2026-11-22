"""Polish lemmatization for BM25, so that `kasku`, `kaskiem` and `kask` count as one word."""

from functools import lru_cache

from simplemma import lemmatize


@lru_cache(maxsize=200_000)
def polish_lemma(word: str) -> str:
    """Return the dictionary form of a Polish word in lowercase; unknown words are returned unchanged."""
    return lemmatize(word, lang="pl").lower()
