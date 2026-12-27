import numpy as np
import pytest

from ironclad.search.features import FEATURES, Product, build
from ironclad.search.lexicon import Lexicon
from ironclad.search.metrics import ndcg
from ironclad.search.text import encode, pad, stem, terms, words


def test_words_keep_decimals_and_model_numbers():
    assert words("LG 2.5mm Cable, 10x13!") == ["lg", "2.5", "mm", "cable", "10x13"]


@pytest.mark.parametrize(
    ("word", "expected"),
    [("dresses", "dress"), ("batteries", "battery"), ("boxes", "box"), ("glass", "glass"), ("bus", "bus")],
)
def test_stemmer_is_gentle(word, expected):
    assert stem(word) == expected


def test_encoding_is_pinned():
    """These ids are baked into the trained model. If this fails, the model must be retrained."""
    assert encode("red shoes", 16)[:3] == [154484, 227018, 171095]


def test_encoding_never_returns_an_empty_row():
    assert encode("???", 16) == [0]
    assert pad([[1, 2, 3], [4]]).tolist() == [[1, 2, 3], [4, 0, 0]]


def test_lexicon_survives_a_round_trip(tmp_path):
    bodies = [terms("red shoe"), terms("blue shoe"), terms("green hat")]
    lexicon = Lexicon.build(bodies, bodies)
    lexicon.save(tmp_path / "lexicon.json.gz")
    assert Lexicon.load(tmp_path / "lexicon.json.gz") == lexicon
    assert lexicon.weight("hat") > lexicon.weight("shoe")


def test_serving_bm25_matches_the_offline_index():
    from ironclad.search.bm25 import BM25

    texts = ["red running shoe", "blue shoe shoe", "green hat with red band"]
    bodies = [terms(t) for t in texts]
    lexicon = Lexicon.build(bodies, bodies)
    offline = BM25(texts).scores("red shoes")
    for i, text in enumerate(texts):
        product = Product(text)
        online = lexicon.bm25(terms("red shoes"), product.counts, product.length)
        assert online == pytest.approx(offline[i], abs=1e-3)


def test_features_describe_the_match():
    bodies = [terms("acme red shoe size 9"), terms("blue hat")]
    lexicon = Lexicon.build(bodies, bodies)
    items = [Product("Red Shoe size 9", brand="Acme", color="Red"), Product("Red shoe size 10", brand="Other")]
    x = build("acme red shoe 9", items, np.array([0.9, 0.1]), lexicon)
    row = [dict(zip(FEATURES, r, strict=True)) for r in x.tolist()]
    assert x.shape == (2, len(FEATURES))
    assert row[0]["brand_match"] == 1
    assert row[1]["brand_match"] == 0
    assert row[0]["number_match"] == 1
    assert row[1]["number_mismatch"] == 1
    assert row[0]["dense_rank"] < row[1]["dense_rank"]


def test_ndcg():
    gains = np.array([1.0, 0.0, 0.1])
    assert ndcg(gains, np.array([3.0, 1.0, 2.0])) == pytest.approx(1)
    assert ndcg(gains, np.array([1.0, 3.0, 2.0])) < 1
    assert ndcg(np.zeros(3), np.arange(3.0)) is None
