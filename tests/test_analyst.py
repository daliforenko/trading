import time

import pytest

from sentiment import analyst, sources, store

from .conftest import article, proposal, run

KNOWN = {1: article(1), 2: article(2)}


# --- validating what the model proposes -----------------------------------------------------


def test_clean_candidate_normalises_a_valid_proposal():
    c = analyst._clean_candidate(proposal(instrument="mu", direction="LONG", article_ids=["A1", 2, 999]), KNOWN)
    assert (c["instrument"], c["direction"], c["horizon_days"], c["conviction"]) == ("MU", "long", 45, 4)
    assert [a["n"] for a in c["_cited"]] == [1, 2]  # unknown id 999 is ignored


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"instrument": "not a symbol!"}, "invalid instrument"),
        ({"direction": "sideways"}, "invalid direction"),
        ({"horizon_days": 6}, "below the 7d minimum"),
        ({"horizon_days": None}, "below the 7d minimum"),
        ({"article_ids": [999]}, "cites no known article"),
        ({"article_ids": []}, "cites no known article"),
        ({"title": ""}, "missing title or thesis"),
        ({"thesis": None}, "missing title or thesis"),
    ],
)
def test_clean_candidate_rejects(change, reason):
    assert reason in analyst._clean_candidate(proposal(**change), KNOWN)


def test_clean_candidate_clamps_horizon_and_conviction():
    c = analyst._clean_candidate(proposal(horizon_days=900, conviction=11), KNOWN)
    assert c["horizon_days"] == analyst.MAX_HORIZON and c["conviction"] == 5
    assert analyst._clean_candidate(proposal(conviction=None), KNOWN)["conviction"] == 1


# --- the critic's answers become a verdict in code -----------------------------------------


def critique(fake_llm, **answers):
    fake_llm.critic = {"weak_legs": ["leg"], "core_thesis": "core", "fatal": "none", "priced_in": "no", "conviction": 3, **answers}
    return run(analyst._critique(analyst._clean_candidate(proposal(), KNOWN)))


def test_critic_accepts_a_sound_core_thesis(fake_llm):
    out = critique(fake_llm)
    assert out["verdict"] == "accept" and out["reject_reason"] == "" and out["issues"] == ["leg"]
    assert fake_llm.calls[0][2]["thinking"] is True


def test_critic_doubt_alone_does_not_reject(fake_llm):
    assert critique(fake_llm, conviction=2, priced_in="partly")["verdict"] == "accept"


@pytest.mark.parametrize(
    "answers, reason",
    [
        ({"fatal": "chasing"}, "fatal flaw: chasing"),
        ({"fatal": "rumor_only"}, "fatal flaw: rumor only"),
        ({"fatal": "contradicted"}, "fatal flaw: contradicted"),
        ({"fatal": None}, "fatal flaw"),  # an unanswered question is not a pass
        ({"priced_in": "fully"}, "fully priced in"),
        ({"conviction": 1}, "critic conviction 1"),
    ],
)
def test_critic_rejects(fake_llm, answers, reason):
    out = critique(fake_llm, **answers)
    assert out["verdict"] == "reject" and reason in out["reject_reason"]


@pytest.mark.parametrize("given, expected", [(3, 7), (400, analyst.MAX_HORIZON), (None, 45), (60, 60)])
def test_critic_horizon_stays_within_limits(fake_llm, given, expected):
    assert critique(fake_llm, horizon_days=given)["horizon_days"] == expected


# --- gating ---------------------------------------------------------------------------------


def screen(proposals, taken=(), slots=2, price_of=None):
    log = []
    return run(analyst.screen(proposals, KNOWN, set(taken), slots, log, price_of)), log


def test_screen_keeps_the_lower_conviction_and_the_critics_horizon(fake_llm):
    fake_llm.critic = {"fatal": "none", "priced_in": "no", "conviction": 2, "horizon_days": 90}
    accepted, log = screen([proposal(conviction=5)])
    assert accepted[0]["conviction"] == 2 and accepted[0]["horizon_days"] == 90
    assert any("changed the horizon from 45d to 90d" in line for line in log)


def test_screen_takes_strongest_first_and_respects_the_slot_cap(fake_llm):
    accepted, log = screen([proposal(instrument="AMD", conviction=3), proposal(instrument="NVDA", conviction=5)], slots=1)
    assert [c["instrument"] for c in accepted] == ["NVDA"]
    assert any("AMD: no free slot" in line for line in log)


def test_screen_with_no_slots_accepts_nothing(fake_llm):
    assert screen([proposal()], slots=0)[0] == []
    assert fake_llm.count("critic") == 0


def test_screen_blocks_an_instrument_that_already_has_a_call(fake_llm):
    accepted, log = screen([proposal()], taken={"MU"})
    assert accepted == [] and "already has an open call" in log[0]


def test_screen_blocks_duplicates_within_one_run(fake_llm):
    accepted, _ = screen([proposal(conviction=5), proposal(conviction=4, direction="short")])
    assert len(accepted) == 1


def test_screen_drops_low_conviction_without_asking_the_critic(fake_llm):
    accepted, log = screen([proposal(conviction=analyst.MIN_CONVICTION - 1)])
    assert accepted == [] and "below" in log[0] and fake_llm.count("critic") == 0


def test_screen_drops_what_the_critic_rejects(fake_llm):
    fake_llm.critic = {"fatal": "chasing", "priced_in": "fully", "conviction": 1}
    accepted, log = screen([proposal()])
    assert accepted == [] and "rejected by critic long MU: fatal flaw: chasing" in log[0]


def test_untradable_symbol_is_dropped_and_frees_its_slot(fake_llm):
    async def price_of(instrument):
        return None if instrument == "ZZZQ" else 100.0

    accepted, log = screen([proposal(instrument="ZZZQ", conviction=5), proposal(instrument="MU", conviction=4)], slots=1, price_of=price_of)
    assert [c["instrument"] for c in accepted] == ["MU"] and accepted[0]["entry_price"] == 100.0
    assert any("not a tradable symbol" in line for line in log)


# --- triage ---------------------------------------------------------------------------------


def test_grade_clamps_and_ignores_unknown_ids(fake_llm):
    fake_llm.triage = lambda user: {"items": [
        {"id": "A1", "materiality": 9, "kind": "rumor", "why": "x"},
        {"id": 2, "materiality": -3},
        {"id": 77, "materiality": 3},
    ]}
    rows = run(analyst.grade([article(1), article(2)]))
    assert rows == [(3, "rumor", "x", 1), (0, "", "", 2)]
    assert fake_llm.calls[0][2]["thinking"] is False


def test_line_prefers_the_digest_over_the_feed_summary():
    assert "full text digest" in analyst._line(article(1, digest="full text digest"))
    assert " -- s" in analyst._line(article(1, digest=None))


# --- open calls -----------------------------------------------------------------------------


def make_call(**kw):
    return store.create_call({"instrument": "MU", "direction": "long", "horizon_days": 30, "conviction": 3, "title": "t", "thesis": "th", "entry_price": 100.0, **kw})


def test_engine_closes_an_unreviewed_call(db, sent):
    cid = make_call()
    run(analyst._apply_updates([{"call_id": cid, "action": "close", "reason": "played out"}], store.list_calls(status="open"), None, []))
    call = store.get_call(cid)
    assert call["status"] == "closed" and call["close_reason"] == "played out" and call["close_price"] == 100.0
    assert len(sent) == 1 and "Call closed by the analyst" in sent[0]


def test_engine_never_closes_a_reviewed_call_and_says_so_once(db, sent):
    cid = make_call()
    store.review_call(cid, "confirmed", "checked", "claude-code", {})
    update = [{"call_id": cid, "action": "close", "reason": "would close"}]
    for _ in range(2):  # two daily runs
        run(analyst._apply_updates(update, store.list_calls(status="open"), None, []))
    call = store.get_call(cid)
    assert call["status"] == "open"
    assert [e["kind"] for e in call["events"]].count("close_suggested") == 1
    assert len(sent) == 1 and "would now close a call you reviewed" in sent[0]


def test_keep_and_unknown_updates_do_nothing(db, sent):
    cid = make_call()
    run(analyst._apply_updates([{"call_id": cid, "action": "keep"}, {"call_id": 999, "action": "close"}], store.list_calls(status="open"), None, []))
    assert store.get_call(cid)["status"] == "open" and sent == []


# --- a whole run ----------------------------------------------------------------------------


@pytest.fixture
def world(db, fake_llm, sent, monkeypatch):
    """Feeds, prices and article pages without the network."""
    now = int(time.time())

    async def tech_news(client):
        titles = ["SK Hynix fab fire halts DRAM output", "TrendForce raises contract price forecast", "Samsung will not add wafer starts"]
        return [{"title": titles[i], "summary": "s", "url": f"https://example.com/{i}", "source": "Reuters", "published": now - 3600} for i in range(3)], ["CoinDesk"]

    async def quote_price(client, symbol):
        return {"price": {"MU": 100.0, "QQQ": 500.0, "BTC-USD": 40000.0}.get(symbol)}

    async def article_text(client, url, title=""):
        return "x" * 2000

    monkeypatch.setattr(sources, "tech_news", tech_news)
    monkeypatch.setattr(sources, "quote_price", quote_price)
    monkeypatch.setattr(sources, "article_text", article_text)
    return fake_llm


def cited():
    return [a["n"] for a in store.articles(store.TECH, 0)]


def test_run_opens_a_call_with_evidence_benchmark_and_notification(world, sent):
    world.triage = None
    run(analyst._ingest([]))
    world.synthesis = {"developments": [{"title": "d", "summary": "s"}], "calls": [proposal(article_ids=cited())], "open_call_updates": []}
    result = run(analyst.run())
    assert result == {"accepted": 1}
    call = store.list_calls()[0]
    assert (call["instrument"], call["entry_price"], call["benchmark"], call["benchmark_entry"]) == ("MU", 100.0, "QQQ", 500.0)
    assert call["review_status"] == "unreviewed" and len(call["evidence"]) == 3 and call["critique"]["verdict"] == "accept"
    assert len(sent) == 1 and "New call, awaiting review" in sent[0]
    last = store.last_run()
    assert (last["accepted"], last["candidates"], last["error"]) == (1, 1, None)
    assert any("feeds unavailable: CoinDesk" in line for line in last["log"])
    assert any("read 3 of 3 material articles in full" in line for line in last["log"])


def test_run_does_not_repeat_a_call_on_the_same_instrument(world):
    run(analyst._ingest([]))
    world.synthesis = {"calls": [proposal(article_ids=cited())]}
    run(analyst.run())
    run(analyst.run())
    assert len(store.list_calls()) == 1


def test_crypto_calls_have_no_benchmark(world):
    run(analyst._ingest([]))
    world.synthesis = {"calls": [proposal(instrument="BTC-USD", direction="short", article_ids=cited())]}
    run(analyst.run())
    call = store.list_calls()[0]
    assert call["benchmark"] is None and call["benchmark_entry"] is None


def test_run_respects_the_cap_on_open_calls(world, monkeypatch):
    monkeypatch.setattr(analyst, "MAX_OPEN", 1)
    make_call(instrument="NVDA")
    run(analyst._ingest([]))
    world.synthesis = {"calls": [proposal(article_ids=cited())]}
    assert run(analyst.run()) == {"accepted": 0}


def test_a_rejected_call_blocks_its_instrument_but_not_a_slot(world, monkeypatch):
    monkeypatch.setattr(analyst, "MAX_OPEN", 1)
    cid = make_call(instrument="NVDA")
    store.review_call(cid, "rejected", "not convinced", "claude-code", {})
    run(analyst._ingest([]))
    world.synthesis = {"calls": [proposal(instrument="NVDA", conviction=5, article_ids=cited()), proposal(article_ids=cited())]}
    run(analyst.run())
    assert sorted(c["instrument"] for c in store.list_calls()) == ["MU", "NVDA"]
    assert "do not propose these again" in next(u for s, u, _ in world.calls if s == "synthesis")


def test_run_records_a_failure_instead_of_raising(world, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("model down")

    monkeypatch.setattr(analyst, "synthesise", boom)
    result = run(analyst.run())
    assert "model down" in result["error"] and "model down" in store.last_run()["error"]


def test_run_without_an_llm_is_recorded_as_an_error(db, monkeypatch):
    monkeypatch.setattr(analyst.llm, "BASE_URL", "")
    assert "not configured" in run(analyst.run())["error"]


# --- clustering -----------------------------------------------------------------------------


def story(n, source, title, hours=0, **kw):
    return article(n, title, **{"source": source, "published": 1_800_000_000 + hours * 3600, "materiality": 2, **kw})


def test_the_same_story_from_several_outlets_becomes_one_item():
    stories = analyst.cluster([
        story(1, "CNBC", "Samsung to acquire Modexus Solutions for $14.5 billion in AI cooling push"),
        story(2, "The Register", "Samsung takes a chill bill: $14.5 billion for datacenter cooling outfit Modexus", 5),
        story(3, "CNBC Tech", "Samsung to acquire Modexus Solutions for $14.5 billion in AI cooling push", 1),
        story(4, "Reuters", "Fortinet says a complete fix is several weeks away", 2),
    ])
    assert len(stories) == 2
    samsung = stories[0]
    assert samsung["outlets"] == 2  # CNBC and CNBC Tech are one outlet
    assert sorted(o["source"] for o in samsung["also"]) == ["CNBC Tech", "The Register"] or samsung["n"] != 1
    assert "+1 more (The Register)" in analyst._line(samsung) or "+1 more (CNBC)" in analyst._line(samsung)
    assert stories[1]["also"] == [] and "more" not in analyst._line(stories[1])


def test_template_headlines_about_different_companies_stay_apart():
    stories = analyst.cluster([
        story(1, "Yahoo Finance", "What Sent AMD Stock Lower On Friday?"),
        story(2, "Yahoo Finance", "Why Is Cerebras Stock Falling?", 1),
        story(3, "Yahoo Finance", "Why Did CoreWeave Stock Fall So Hard?", 2),
    ])
    assert len(stories) == 3


def test_a_follow_up_days_later_is_a_new_story():
    title = "Nvidia delays 10-Q report and investigates former sales chief"
    assert len(analyst.cluster([story(1, "CNBC", title), story(2, "Reuters", title, 24 * 5)])) == 2
    assert len(analyst.cluster([story(1, "CNBC", title), story(2, "Reuters", title, 24)])) == 1


def test_the_article_that_was_read_in_full_leads_its_cluster():
    title = "Anthropic restricts Claude models from being used to break cryptography"
    stories = analyst.cluster([
        story(1, "Techmeme", title),
        story(2, "TechCrunch", title, 1, digest="Full text digest."),
        story(3, "CNBC", title, 2, materiality=3),
    ])
    assert stories[0]["n"] == 2 and stories[0]["materiality"] == 3  # the cluster carries its highest grade
    assert stories[0]["outlets"] == 2  # Techmeme relays; it is not an independent outlet


def test_stories_are_ordered_by_grade_then_coverage():
    a = "Chrome to distrust P-256 certificate authority keys in March"
    stories = analyst.cluster([
        story(1, "Ars Technica", "Colocation provider opens Madrid facility"),
        story(2, "Reuters", a, 1),
        story(3, "BleepingComputer", a, 2),
        story(4, "SEC", "Meta lowers capex range in 8-K filing", 3, materiality=3),
    ])
    assert [s["n"] for s in stories][0] == 4 and stories[1]["outlets"] == 2 and stories[2]["n"] == 1


def test_clustering_nothing_is_fine():
    assert analyst.cluster([]) == []
