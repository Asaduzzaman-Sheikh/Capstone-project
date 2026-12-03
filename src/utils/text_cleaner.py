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
            
        stop_words = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        return stop_words, lemmatizer
    
def clean_text(text: str) -> str:
    """
        Clean a single string:
        1. Remove URLs
        2. Remove digits
        3. Lowercase
        4. Remove punctuation
        5. Collapse whitespace
        6. Remove stopwords
        7. Lemmatize

        Returns the cleaned string. If input is not a string (NaN, None), returns "".
        """
    if not isinstance(text, str):
        return ""
    stop_words, lemmatizer = _get_nltk_resources()
    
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