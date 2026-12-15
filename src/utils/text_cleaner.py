import re 
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from src.logger import get_logger 
logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_nltk_resources():
    """ 
    Lazily download NLTK resources once, and cache the stopwords + lemmatizer for future use.
    """
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
            logger.info(f"NLTK resource already downloaded: {pkg}")
        except LookupError:
            logger.info(f"Downloading NLTK resource: {pkg}")
            nltk.download(pkg, quiet=True)
            logger.info(f"NLTK resource downloaded: {pkg}")
    
    # Moved outside the loop
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    stop_words, lemmatizer = _get_nltk_resources()
    
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    
    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    
    # Remove digits
    text = "".join(ch for ch in text if not ch.isdigit())
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = text.replace(":", "")
    
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    # Remove stopwords
    tokens = [w for w in text.split() if w not in stop_words]
    
    # Lemmatize
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    
    return " ".join(tokens)