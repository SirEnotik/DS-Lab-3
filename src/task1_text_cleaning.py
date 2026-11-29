"""Task 1: Text Cleaning and Tokenization."""
import re
from typing import List
import nltk
from nltk.tokenize import word_tokenize

# Make sure tokenizer models are available (newer NLTK versions use punkt_tab)
for _resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_resource}")
    except LookupError:
        nltk.download(_resource, quiet=True)


def clean_and_tokenize(text: str) -> List[str]:
    """
    Clean text by removing punctuation, converting to lowercase, and tokenizing.

    Args:
        text (str): The input text string to clean and tokenize.

    Returns:
        List[str]: A list of tokens (words).

    Raises:
        ValueError: If text is None or empty.
        TypeError: If text is not a string.

    Example:
        >>> clean_and_tokenize("Hello, World!")
        ['hello', 'world']
    """
    if not isinstance(text, str):
        raise TypeError("Input text must be a string")
    if not text.strip():
        raise ValueError("Input text cannot be empty")

    # Remove punctuation (underscore is part of \w, so drop it separately)
    cleaned = re.sub(r"[^\w\s]|_", " ", text.lower())
    tokens = word_tokenize(cleaned)
    return tokens


if __name__ == "__main__":
    example_text = (
        "Cleans the input text by removing punctuation and converting it to lowercase, "
        "then tokenizes it into individual words."
    )
    print(clean_and_tokenize(example_text))

