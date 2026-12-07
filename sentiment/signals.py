"""Turn scored headlines + Reddit buzz into a sentiment score and a call.

Sentiment only -- no price or technical input reaches the signal.

score (-100..+100)
    Recency-weighted mean of headline sentiment over the last 72h (24h
    half-life; headlines that don't name the company count a quarter), squashed
    with tanh, then amplified by up to 25% when Reddit mentions are rising.
    Reddit data here is mention *volume*, which has no direction of its own,
    so it only strengthens whichever way the news already leans.

call
    BUY at score >= +25, SELL at <= -25, otherwise HOLD. With fewer than
    4 recent headlines confidence is "low" and the call is forced to HOLD.
"""

import math
import time

WINDOW_H = 72
HALF_LIFE_H = 24
BUY_AT, SELL_AT = 25, -25
MIN_ARTICLES = 4
NEUTRAL_BAND = 0.05  # |headline score| below this counts as neutral


def _weighted_mean(articles: list[dict], now: float) -> float:
    num = den = 0.0
    for a in articles:
        age_h = max(0.0, (now - a["published"]) / 3600)
        w = 0.5 ** (age_h / HALF_LIFE_H) * a.get("relevance", 1.0)
        num += w * a["score"]
        den += w
    return num / den if den else 0.0


def daily_trend(articles: list[dict], now: float, days: int = 7) -> list[dict]:
    """Mean headline sentiment per day, oldest first. `score` is None on empty days."""
    buckets: list[list[float]] = [[] for _ in range(days)]
    for a in articles:
        idx = days - 1 - int((now - a["published"]) // 86400)
        if 0 <= idx < days:
            buckets[idx].append(a["score"])
    return [
        {
            "days_ago": days - 1 - i,
            "score": round(100 * math.tanh(2.5 * sum(b) / len(b))) if b else None,
            "n": len(b),
        }
        for i, b in enumerate(buckets)
    ]


def compute(articles: list[dict], reddit: dict | None = None, now: float | None = None) -> dict:
    now = now or time.time()
    recent = [a for a in articles if now - a["published"] <= WINDOW_H * 3600]
    news = _weighted_mean(recent, now)

    buzz = 0.0
    if reddit and reddit["mentions"] >= 10:
        buzz = (reddit["mentions"] - reddit["mentions_24h_ago"]) / max(reddit["mentions_24h_ago"], 10)
    amplifier = 1 + 0.25 * min(max(buzz, 0.0), 1.0)
    score = round(max(-100.0, min(100.0, 100 * math.tanh(2.5 * news) * amplifier)))

    pos = sum(1 for a in recent if a["score"] > NEUTRAL_BAND)
    neg = sum(1 for a in recent if a["score"] < -NEUTRAL_BAND)
    agreement = (pos if score >= 0 else neg) / (pos + neg) if pos + neg else 0.0
    if len(recent) < MIN_ARTICLES:
        confidence = "low"
    elif len(recent) >= 8 and agreement >= 0.7:
        confidence = "high"
    else:
        confidence = "medium"

    call = "HOLD"
    if confidence != "low":
        call = "BUY" if score >= BUY_AT else "SELL" if score <= SELL_AT else "HOLD"

    return {
        "score": score,
        "news_score": round(100 * math.tanh(2.5 * news)),
        "call": call,
        "confidence": confidence,
        "articles": len(recent),
        "positive": pos,
        "negative": neg,
        "neutral": len(recent) - pos - neg,
        "buzz_change_pct": round(buzz * 100) if reddit else None,
        "trend": daily_trend(articles, now),
    }


def mood_label(score: float) -> str:
    if score >= 40:
        return "Bullish"
    if score >= 15:
        return "Optimistic"
    if score > -15:
        return "Neutral"
    if score > -40:
        return "Cautious"
    return "Bearish"
