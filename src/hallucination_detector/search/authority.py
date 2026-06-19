"""Source-credibility tiering for web search results.

Classifies a result URL into one of three tiers, used to (a) order evidence
shown to the judge and (b) modulate the web detector's confidence so that a
claim "confirmed" only by unknown blogs counts for less than one backed by
NASA, Wikipedia, a .gov/.edu site, or an established news/science outlet.

    HIGH    encyclopedias, .gov/.edu/.mil/.int, major science & news institutions
    MEDIUM  social / user-generated platforms with some signal (Reddit, Quora,
            Instagram, YouTube, Medium, Stack Exchange, ...)
    LOW     everything else — unknown blogs and forums (the default)
"""

from __future__ import annotations

from enum import IntEnum
from urllib.parse import urlparse


class AuthorityTier(IntEnum):
    """Ordered credibility tier (HIGH > MEDIUM > LOW)."""

    LOW = 0
    MEDIUM = 1
    HIGH = 2


# Authoritative TLDs (single-label suffix) and gov/academic ccTLD endings.
_HIGH_TLD_SUFFIXES = (".gov", ".edu", ".mil", ".int")
_HIGH_CCTLD_SUFFIXES = (
    ".gov.uk",
    ".ac.uk",
    ".nhs.uk",
    ".gov.au",
    ".edu.au",
    ".gov.ca",
    ".gc.ca",
    ".gov.in",
    ".ac.in",
    ".edu.in",
    ".go.jp",
    ".ac.jp",
    ".gov.za",
    ".ac.za",
    ".edu.cn",
    ".ac.cn",
    ".edu.sg",
    ".ac.nz",
    ".edu.hk",
    ".ac.kr",
    ".edu.tw",
    ".ac.il",
    ".edu.mx",
    ".ac.at",
    ".edu.br",
    ".edu.sa",
)

# Curated authoritative domains that aren't captured by TLD alone.
_HIGH_DOMAINS = frozenset(
    {
        "wikipedia.org",
        "wikimedia.org",
        "wiktionary.org",
        "britannica.com",
        "encyclopedia.com",
        "merriam-webster.com",
        "un.org",
        "who.int",
        "europa.eu",
        "imf.org",
        "worldbank.org",
        "nature.com",
        "science.org",
        "sciencedirect.com",
        "springer.com",
        "link.springer.com",
        "ieee.org",
        "acm.org",
        "arxiv.org",
        "jstor.org",
        "pnas.org",
        "cell.com",
        "thelancet.com",
        "nejm.org",
        "plos.org",
        "biorxiv.org",
        "medrxiv.org",
        "frontiersin.org",
        # physics / earth / space science bodies (and UCAR, per common science Q&A)
        "aps.org",
        "aip.org",
        "iop.org",
        "agu.org",
        "ametsoc.org",
        "ucar.edu",
        "esa.int",
        "cern.ch",
        "home.cern",
        "royalsociety.org",
        "nationalacademies.org",
        "scientificamerican.com",
        "mayoclinic.org",
        "nationalgeographic.com",
        "smithsonianmag.com",
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "npr.org",
        "pbs.org",
        "economist.com",
    }
)

# Known UGC / social / Q&A platforms — some signal, but not authoritative.
_MEDIUM_DOMAINS = frozenset(
    {
        "reddit.com",
        "quora.com",
        "instagram.com",
        "twitter.com",
        "x.com",
        "facebook.com",
        "youtube.com",
        "youtu.be",
        "medium.com",
        "stackexchange.com",
        "stackoverflow.com",
        "superuser.com",
        "serverfault.com",
        "askubuntu.com",
        "mathoverflow.net",
        "linkedin.com",
        "tiktok.com",
        "pinterest.com",
        "substack.com",
        "github.com",
        "news.ycombinator.com",
    }
)

_TIER_CONFIDENCE_WEIGHT = {
    AuthorityTier.HIGH: 1.0,
    AuthorityTier.MEDIUM: 0.7,
    AuthorityTier.LOW: 0.4,
}

_TIER_LABEL = {
    AuthorityTier.HIGH: "high",
    AuthorityTier.MEDIUM: "medium",
    AuthorityTier.LOW: "low",
}


def domain_of(url: str) -> str:
    """Extract the lowercase registrable host from a URL ('' if unparseable)."""
    if not url:
        return ""
    candidate = url if "://" in url else f"//{url}"
    netloc = urlparse(candidate).netloc.lower()
    netloc = netloc.split("@")[-1].split(":")[0]  # drop credentials + port
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc


def _normalize_domain(value: str) -> str:
    """Normalize a user-supplied trusted domain (accepts bare host or full URL)."""
    value = value.strip().lower()
    if "://" in value or "/" in value:
        value = domain_of(value)
    if value.startswith("www."):
        value = value[4:]
    return value


def _matches(domain: str, candidates: frozenset[str]) -> bool:
    return any(domain == d or domain.endswith(f".{d}") for d in candidates)


class SourceClassifier:
    """Classifies result URLs into credibility tiers.

    Built-in HIGH/MEDIUM domain lists can be extended per-deployment via
    ``extra_high``/``extra_medium`` (e.g. add your institution's domains, or a
    specific ``.ca``/``.cn`` university that TLD rules don't catch).
    """

    def __init__(
        self,
        *,
        extra_high: list[str] | tuple[str, ...] = (),
        extra_medium: list[str] | tuple[str, ...] = (),
    ) -> None:
        self._high = _HIGH_DOMAINS | frozenset(_normalize_domain(d) for d in extra_high if d)
        self._medium = _MEDIUM_DOMAINS | frozenset(_normalize_domain(d) for d in extra_medium if d)

    def classify(self, url: str) -> AuthorityTier:
        domain = domain_of(url)
        if not domain:
            return AuthorityTier.LOW
        if domain.endswith(_HIGH_TLD_SUFFIXES) or domain.endswith(_HIGH_CCTLD_SUFFIXES):
            return AuthorityTier.HIGH
        if _matches(domain, self._high):
            return AuthorityTier.HIGH
        if _matches(domain, self._medium):
            return AuthorityTier.MEDIUM
        return AuthorityTier.LOW


_DEFAULT_CLASSIFIER = SourceClassifier()


def classify_source(url: str) -> AuthorityTier:
    """Return the credibility tier for a result URL (using built-in lists)."""
    return _DEFAULT_CLASSIFIER.classify(url)


def tier_confidence_weight(tier: AuthorityTier) -> float:
    """Multiplier applied to judge confidence based on source credibility."""
    return _TIER_CONFIDENCE_WEIGHT[tier]


def tier_label(tier: AuthorityTier) -> str:
    """Human-readable tier name ('high' | 'medium' | 'low')."""
    return _TIER_LABEL[tier]
