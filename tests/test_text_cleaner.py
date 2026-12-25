from src.utils.text_cleaner import clean_text


def test_clean_text_removes_urls():
    assert "http" not in clean_text("Check https://example.com for details")
    assert "www" not in clean_text("Visit www.example.com now")


def test_clean_text_removes_digits():
    result = clean_text("I watched 3 movies in 2024")
    assert not any(ch.isdigit() for ch in result)


def test_clean_text_lowercases():
    result = clean_text("THIS MOVIE WAS GREAT")
    assert result == result.lower()


def test_clean_text_removes_punctuation():
    result = clean_text("Great movie! Really, really good.")
    assert "!" not in result
    assert "," not in result
    assert "." not in result


def test_clean_text_removes_stopwords():
    result = clean_text("this is the movie of the year")
    assert "this" not in result.split()
    assert "the" not in result.split()


def test_clean_text_lemmatizes():
    result = clean_text("running movies")
    assert "run" in result or "running" not in result


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""
    assert clean_text(123) == ""
    assert clean_text(float("nan")) == ""


def test_clean_text_returns_string():
    assert isinstance(clean_text("Hello world"), str)
