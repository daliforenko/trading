import pytest

from sentiment import sources

from .conftest import run

RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Chips rally &amp; rally - Reuters</title><link>https://example.com/a</link>
  <description>&lt;p&gt;Body &lt;b&gt;text&lt;/b&gt;&lt;/p&gt;</description>
  <pubDate>Mon, 07 Dec 2026 10:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source></item>
<item><title>No source here</title><link>javascript:alert(1)</link><pubDate>garbage</pubDate></item>
<item><title></title><link>https://example.com/empty</link></item>
</channel></rss>"""

ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>Kernel 7.4 released</title><link rel="alternate" href="https://example.org/k"/>
  <link rel="replies" href="https://example.org/comments"/>
  <summary>Faster &lt;i&gt;everything&lt;/i&gt;</summary><updated>2026-12-07T10:00:00Z</updated></entry>
</feed>"""


def test_rss_items_are_cleaned():
    first, second = sources._parse_rss(RSS, "Feed")
    assert first["title"] == "Chips rally & rally"  # entity decoded, " - Publisher" suffix removed
    assert (first["source"], first["url"], first["summary"]) == ("Reuters", "https://example.com/a", "Body  text")
    assert first["published"] == 1796637600
    assert second["source"] == "Feed" and second["url"] == ""  # only http(s) links survive
    assert second["published"] > 0  # an unparseable date falls back to now


def test_atom_entries_are_parsed():
    (entry,) = sources._parse_rss(ATOM, "LWN")
    assert (entry["title"], entry["url"], entry["source"]) == ("Kernel 7.4 released", "https://example.org/k", "LWN")
    assert entry["summary"] == "Faster  everything" and entry["published"] == 1796637600


def test_malicious_xml_is_refused():
    bomb = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><rss><channel><item><title>&b;</title></item></channel></rss>'
    with pytest.raises(Exception):
        sources._parse_rss(bomb, "x")


@pytest.mark.parametrize(
    "url, public",
    [
        ("https://8.8.8.8/x", True),
        ("http://127.0.0.1:8787/", False),
        ("http://10.0.0.30/", False),
        ("http://192.168.1.200/", False),
        ("http://169.254.169.254/latest/meta-data", False),
        ("http://100.100.100.100/", False),  # tailnet range
        ("http://[::1]/", False),
        ("file:///etc/passwd", False),
        ("ftp://8.8.8.8/", False),
        ("https:///nohost", False),
    ],
)
def test_only_public_http_addresses_may_be_fetched(url, public):
    assert run(sources._is_public(url)) is public


def test_link_pages_are_never_fetched():
    assert run(sources.article_text(None, "https://www.techmeme.com/261207/p25#a261207p25")) == ""
    assert run(sources.article_text(None, "https://news.ycombinator.com/item?id=1")) == ""


def test_extraction_falls_back_when_the_extractor_misses_the_story(monkeypatch):
    monkeypatch.setattr(sources.trafilatura, "extract", lambda page, **kw: "Related links about something else entirely")
    monkeypatch.setattr(sources.trafilatura, "html2txt", lambda page: "Google and Mozilla are kicking out P-256 keys")
    assert "kicking out" in sources._extract("<html>", "Google, Mozilla kicking out P-256")
    monkeypatch.setattr(sources.trafilatura, "extract", lambda page, **kw: "Google and Mozilla kicking out the curve")
    assert sources._extract("<html>", "Google, Mozilla kicking out P-256").endswith("the curve")


@pytest.mark.parametrize("symbol, benchmark", [("NVDA", "QQQ"), ("SMH", "QQQ"), ("BTC-USD", None), ("EURUSD=X", None), ("^VIX", None)])
def test_benchmark(symbol, benchmark):
    assert sources.benchmark_for(symbol) == benchmark
