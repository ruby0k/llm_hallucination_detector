"""Spec for source-credibility tiering of web results."""

import pytest

from hallucination_detector.search.authority import (
    AuthorityTier,
    SourceClassifier,
    classify_source,
    domain_of,
    tier_confidence_weight,
    tier_label,
)


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://en.wikipedia.org/wiki/Hamlet", AuthorityTier.HIGH),
        ("https://www.nasa.gov/mission", AuthorityTier.HIGH),
        ("https://example.edu/page", AuthorityTier.HIGH),  # .edu TLD
        ("https://www.nhs.gov.uk/x", AuthorityTier.HIGH),  # gov ccTLD
        ("https://www.nature.com/articles/x", AuthorityTier.HIGH),
        ("https://www.reuters.com/world", AuthorityTier.HIGH),
        ("https://scied.ucar.edu/learning-zone", AuthorityTier.HIGH),  # UCAR (.edu)
        ("https://www.aps.org/publications", AuthorityTier.HIGH),  # physics society
        ("https://www.iop.org/x", AuthorityTier.HIGH),
        ("https://home.cern/science", AuthorityTier.HIGH),  # CERN brand TLD
        ("https://physics.harvard.edu/people", AuthorityTier.HIGH),  # uni physics dept
        ("https://www.reddit.com/r/history", AuthorityTier.MEDIUM),
        ("https://quora.com/q", AuthorityTier.MEDIUM),
        ("https://www.instagram.com/p/abc", AuthorityTier.MEDIUM),
        ("https://medium.com/@someone/post", AuthorityTier.MEDIUM),
        ("https://random-blog-9921.com/post", AuthorityTier.LOW),
        ("https://someforum.net/thread/123", AuthorityTier.LOW),
        ("https://myblog.wordpress.com/2020/01", AuthorityTier.LOW),  # blog host -> low
    ],
)
def test_classify_source(url, expected):
    assert classify_source(url) == expected


def test_classify_garbage_is_low():
    assert classify_source("not a url") == AuthorityTier.LOW
    assert classify_source("") == AuthorityTier.LOW


def test_domain_strips_www_and_scheme():
    assert domain_of("https://www.NASA.gov/x") == "nasa.gov"
    assert domain_of("reddit.com/r/x") == "reddit.com"


def test_tier_ordering():
    assert AuthorityTier.HIGH > AuthorityTier.MEDIUM > AuthorityTier.LOW


def test_tier_confidence_weights_are_ordered():
    assert (
        tier_confidence_weight(AuthorityTier.HIGH)
        > tier_confidence_weight(AuthorityTier.MEDIUM)
        > tier_confidence_weight(AuthorityTier.LOW)
    )
    assert tier_confidence_weight(AuthorityTier.HIGH) == 1.0


def test_tier_labels():
    assert tier_label(AuthorityTier.HIGH) == "high"
    assert tier_label(AuthorityTier.MEDIUM) == "medium"
    assert tier_label(AuthorityTier.LOW) == "low"


def test_source_classifier_extra_high_domains():
    clf = SourceClassifier(extra_high=["mytrusted.example", "https://uottawa.ca/physics"])
    assert clf.classify("https://mytrusted.example/page") == AuthorityTier.HIGH
    # accepts a full URL as the trusted entry and matches subdomains
    assert clf.classify("https://www.uottawa.ca/research") == AuthorityTier.HIGH
    # unknown domains still fall through to LOW
    assert clf.classify("https://random-blog.com/x") == AuthorityTier.LOW


def test_source_classifier_extra_medium_domains():
    clf = SourceClassifier(extra_medium=["myforum.example"])
    assert clf.classify("https://myforum.example/thread") == AuthorityTier.MEDIUM


def test_default_classify_source_matches_classifier():
    assert classify_source("https://en.wikipedia.org/x") == SourceClassifier().classify(
        "https://en.wikipedia.org/x"
    )
