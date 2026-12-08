"""Shared text preprocessing for all sparse retrieval methods.

Spec:
- Lowercase
- Whitespace and punctuation tokenization
- Stopword removal
- Alphanumeric filtering
- No stemming in the index

Also provides Porter stemming helper exclusively for LBM25 runtime exclusion of
candidate terms matching a query token's surface form or stem.
"""

from __future__ import annotations

import re
from typing import FrozenSet, Iterable, List, Set

from nltk.stem import PorterStemmer

# Standard NLTK English stopword list (179 words) bundled directly for
# deterministic, offline-safe reproducibility across environments.
ENGLISH_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "ain", "all", "am",
        "an", "and", "any", "are", "aren", "aren't", "as", "at", "be",
        "because", "been", "before", "being", "below", "between", "both",
        "but", "by", "can", "couldn", "couldn't", "d", "did", "didn",
        "didn't", "do", "does", "doesn", "doesn't", "doing", "don", "don't",
        "down", "during", "each", "few", "for", "from", "further", "had",
        "hadn", "hadn't", "has", "hasn", "hasn't", "have", "haven", "haven't",
        "having", "he", "her", "here", "hers", "herself", "him", "himself",
        "his", "how", "i", "if", "in", "into", "is", "isn", "isn't", "it",
        "it's", "its", "itself", "just", "ll", "m", "ma", "me", "mightn",
        "mightn't", "more", "most", "mustn", "mustn't", "my", "myself",
        "needn", "needn't", "no", "nor", "not", "now", "o", "of", "off", "on",
        "once", "only", "or", "other", "our", "ours", "ourselves", "out",
        "over", "own", "re", "s", "same", "shan", "shan't", "she", "she's",
        "should", "should've", "shouldn", "shouldn't", "so", "some", "such",
        "t", "than", "that", "that'll", "the", "their", "theirs", "them",
        "themselves", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "ve", "very", "was",
        "wasn", "wasn't", "we", "were", "weren", "weren't", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with",
        "won", "won't", "wouldn", "wouldn't", "y", "you", "you'd", "you'll",
        "you're", "you've", "your", "yours", "yourself", "yourselves",
    }
)

# Splits on whitespace and punctuation, retaining only alphanumeric runs.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class SparsePreprocessor:
    """Shared deterministic preprocessor for all sparse retrievers.

    Performs:
      1. Lowercasing
      2. Whitespace and punctuation tokenization
      3. Alphanumeric filtering
      4. Stopword removal
      5. NO stemming (per specification)
    """

    def __init__(self, stopwords: Iterable[str] | None = None) -> None:
        self.stopwords: FrozenSet[str] = (
            ENGLISH_STOPWORDS if stopwords is None else frozenset(stopwords)
        )

    def tokenize(self, text: str) -> List[str]:
        """Preprocess raw text into a list of unstemmed tokens."""
        if not text:
            return []
        tokens = _TOKEN_RE.findall(text.lower())
        return [tok for tok in tokens if tok.isalnum() and tok not in self.stopwords]


_PORTER = PorterStemmer()


def stem_token(token: str) -> str:
    """Return Porter stem of a lowercase token (used only for LBM25 exclusion)."""
    return _PORTER.stem(token.lower())


def query_exclusion_stems(tokens: Iterable[str]) -> Set[str]:
    """Return the set of stems for a sequence of query tokens."""
    return {stem_token(tok) for tok in tokens}
