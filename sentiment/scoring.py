"""Text sentiment: VADER with a finance-headline lexicon layered on top.

VADER is tuned for social media, so out of the box it misreads market language
("shares" and "interest" score positive, "plunges" is unknown). The overrides
below fix the most common cases. Scores are VADER's compound value in [-1, 1].
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Valence on VADER's scale (-4 .. +4).
_FINANCE = {
    # positive
    "beat": 1.8, "beats": 2.0, "beaten": 1.5, "tops": 1.8, "upgrade": 2.2, "upgrades": 2.2,
    "upgraded": 2.2, "outperform": 2.0, "outperforms": 2.0, "overweight": 1.5,
    "bullish": 2.5, "surge": 2.5, "surges": 2.5, "surged": 2.5, "soar": 2.5,
    "soars": 2.5, "soared": 2.5, "rally": 2.0, "rallies": 2.0, "rallied": 2.0,
    "jump": 1.5, "jumps": 1.8, "jumped": 1.8, "climbs": 1.5, "climbed": 1.5,
    "rebound": 1.5, "rebounds": 1.5, "record": 1.2, "upside": 1.5,
    "tailwind": 1.5, "tailwinds": 1.5, "buyback": 1.5, "buybacks": 1.5,
    "raises": 1.2, "raised": 1.0, "breakout": 1.5, "buy": 1.2, "accelerates": 1.2,
    # negative
    "miss": -2.0, "misses": -2.0, "missed": -2.0, "downgrade": -2.5,
    "downgrades": -2.5, "downgraded": -2.5, "underperform": -2.0,
    "underperforms": -2.0, "underweight": -1.5, "bearish": -2.5,
    "plunge": -3.0, "plunges": -3.0, "plunged": -3.0, "tumble": -2.5,
    "tumbles": -2.5, "tumbled": -2.5, "slump": -2.2, "slumps": -2.2,
    "sinks": -2.2, "sink": -2.0, "slides": -1.8, "slide": -1.5, "falls": -1.5,
    "fell": -1.5, "drops": -1.5, "dropped": -1.5, "selloff": -2.5,
    "sell-off": -2.5, "sell": -1.2, "lawsuit": -2.0, "sued": -2.0,
    "probe": -1.5, "investigation": -1.5, "recall": -1.8, "recalls": -1.8,
    "bankruptcy": -3.5, "layoffs": -1.8, "cuts": -1.2, "cut": -1.0,
    "slashes": -1.8, "tariff": -1.2, "tariffs": -1.2, "downside": -1.5,
    "headwind": -1.5, "headwinds": -1.5, "volatile": -1.0, "bubble": -1.5,
    "overvalued": -1.8, "dilution": -1.8, "delisting": -3.0, "halts": -1.5,
    # words VADER scores but that are neutral in market copy
    "share": 0.0, "shares": 0.0, "interest": 0.0, "gross": 0.0, "vice": 0.0,
    "trust": 0.0, "security": 0.0, "securities": 0.0, "yield": 0.0,
    "yields": 0.0, "fool": 0.0, "motley": 0.0, "holding": 0.0, "holdings": 0.0,
    "asset": 0.0, "assets": 0.0, "equity": 0.0, "growth": 0.8, "magnificent": 0.0,
    "energy": 0.0, "play": 0.0, "giant": 0.0, "giants": 0.0, "debt": -0.5,
    "short": 0.0, "option": 0.0, "options": 0.0, "wealth": 0.0, "value": 0.0,
}

_analyzer = SentimentIntensityAnalyzer()
_analyzer.lexicon.update(_FINANCE)


def score(text: str) -> float:
    """Sentiment of a headline/snippet in [-1, 1]."""
    if not text:
        return 0.0
    return _analyzer.polarity_scores(text)["compound"]
