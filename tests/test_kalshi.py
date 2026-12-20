"""Tests for E5, the Kalshi paper test: selection, the paper bet, settlement, caps and records."""
from __future__ import annotations

import io
import json
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import guard, kalshi

NOW = datetime(2026, 11, 29, 15, 0, tzinfo=timezone.utc)
REPO_ROOT = Path(__file__).resolve().parent.parent


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def market(ticker, event, *, bid=0.40, ask=0.44, days=5, volume=5000, interest=1000, status="active", result="", mtype="binary"):
    return {
        "ticker": ticker, "event_ticker": event, "market_type": mtype, "status": status, "result": result,
        "close_time": iso(NOW + timedelta(days=days)), "title": f"title {ticker}", "yes_sub_title": f"sub {ticker}",
        "rules_primary": f"Resolves Yes if {ticker} happens.", "rules_secondary": "fine print",
        "yes_bid_dollars": f"{bid:.4f}", "yes_ask_dollars": f"{ask:.4f}",
        "no_bid_dollars": f"{1 - ask:.4f}", "no_ask_dollars": f"{1 - bid:.4f}",
        "volume_fp": f"{volume:.2f}", "open_interest_fp": f"{interest:.2f}",
    }


def event(ticker, markets, category="Politics", series=None):
    return {"event_ticker": ticker, "series_ticker": series or ticker.split("-")[0], "category": category,
            "title": f"Event {ticker}", "sub_title": "sub", "markets": markets}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeApi:
    """Kalshi's public endpoints and OpenRouter's key endpoint, from fixed data.

    `pages` is a list of pages, each a list of events with their markets nested, as a way to write
    the data down; the fake serves them the way Kalshi does: markets in pages, events and series apart.
    """

    def __init__(self, pages, settled=None, usage=(1.0, 1.4), fee_multiplier=1.0):
        self.market_pages = [[m for e in page for m in e["markets"]] for page in pages]
        self.events = {e["event_ticker"]: e for page in pages for e in page}
        self.settled = settled or {}
        self.usage = list(usage)
        self.fee_multiplier = fee_multiplier
        self.calls: list[str] = []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.calls.append(url)
        if url == guard.OPENROUTER_KEY_URL:
            used = self.usage.pop(0) if len(self.usage) > 1 else self.usage[0]
            return FakeResponse(json.dumps({"data": {"limit": 100, "limit_remaining": 100 - used, "usage": used}}).encode())
        parsed = urllib.parse.urlparse(url)
        path = parsed.path.replace("/trade-api/v2", "")
        query = dict(urllib.parse.parse_qsl(parsed.query))
        if path == "/markets":
            assert query["mve_filter"] == "exclude" and int(query["min_close_ts"]) < int(query["max_close_ts"])
            index = int(query.get("cursor") or 0)
            pages = self.market_pages or [[]]
            body = {"markets": pages[index], "cursor": str(index + 1) if index + 1 < len(pages) else ""}
        elif path == "/series":
            body = {"series": [{"ticker": e["series_ticker"], "category": e["category"]}
                               for e in self.events.values() if e["category"] == query["category"]]}
        elif path.startswith("/series/"):
            body = {"series": {"fee_multiplier": self.fee_multiplier, "fee_type": "quadratic"}}
        elif path.startswith("/events/"):
            ticker = urllib.parse.unquote(path.split("/")[-1])
            e = self.events[ticker]
            body = {"event": {k: v for k, v in e.items() if k != "markets"}, "markets": e["markets"]}
        elif path.startswith("/markets/"):
            ticker = urllib.parse.unquote(path.split("/")[-1])
            body = {"market": self.settled.get(ticker, {"ticker": ticker, "status": "active", "result": ""})}
        else:
            raise AssertionError(f"unexpected url {url}")
        return FakeResponse(json.dumps(body).encode())


class FakeBot:
    def __init__(self, answers):
        self.answers = answers
        self.seen: list[str] = []

    async def forecast_questions(self, questions, return_exceptions=False):
        out = []
        for q in questions:
            self.seen.append(q.question_text)
            answer = self.answers.get(q.question_text, 0.5)
            out.append(answer if isinstance(answer, BaseException) else SimpleNamespace(prediction=answer))
        return out


def fake_question(e, m):
    return SimpleNamespace(question_text=m["ticker"], resolution_criteria=m["rules_primary"])


def raw_config(**changes) -> dict:
    raw = json.loads((REPO_ROOT / "config" / "kalshi_paper.json").read_text())
    raw["enabled"] = True          # test runs start switched on, whatever the shipped switch says
    raw.update(changes)
    return raw


@pytest.fixture
def workspace(tmp_path, monkeypatch, base_config):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    cfg_path = tmp_path / "kalshi.json"
    bot_cfg = dict(base_config)
    bot_cfg["budget"] = {**base_config["budget"], "funded_usd": 50.0}
    (tmp_path / "bot.json").write_text(json.dumps(bot_cfg))

    def write(**changes):
        cfg_path.write_text(json.dumps(raw_config(**changes)))

    def run(api, bot, now=NOW):
        return kalshi.run(["--config", str(cfg_path), "--bot-config", str(tmp_path / "bot.json"), "--records", str(tmp_path / "rec")],
                          now=now, opener=api, bot_factory=lambda: bot, question_factory=fake_question)

    def rows(name):
        return guard.read_records(tmp_path / "rec" / f"{name}.jsonl")

    write()
    return SimpleNamespace(write=write, run=run, rows=rows, folder=tmp_path / "rec")


# ----------------------------------------------------------------------- config


def test_shipped_config_is_capped_and_paper_only():
    cfg = kalshi.load_config(REPO_ROOT / "config" / "kalshi_paper.json")
    assert isinstance(cfg.enabled, bool) and cfg.budget_usd == 15.0 and cfg.predictions_per_market == 2
    assert cfg.max_markets_per_day * 2 <= 12 and cfg.max_cost_per_run_usd <= 2.0
    assert "Sports" in cfg.excluded_categories
    text = (REPO_ROOT / "agent" / "kalshi.py").read_text()
    assert "/portfolio" not in text and "orders" not in text.replace("no orders", "").replace("No orders", "")


@pytest.mark.parametrize("change", [{"budget_usd": -1}, {"min_days_to_close": 20}, {"min_price": 0.95}, {"contracts_per_bet": 0},
                                    {"last_open_date": "soon"}, {"min_edge": True}])
def test_bad_config_is_refused(change):
    with pytest.raises(guard.ConfigError):
        kalshi.parse_config(raw_config(**change))


# ----------------------------------------------------------------------- fees and the paper bet


def test_taker_fee_matches_kalshis_formula_rounded_up_to_the_cent():
    assert kalshi.taker_fee(0.50, 10) == 0.18   # 0.07 x 10 x 0.25 = 0.175
    assert kalshi.taker_fee(0.99, 10) == 0.01   # 0.00693
    assert kalshi.taker_fee(0.50, 100) == 1.75
    assert kalshi.taker_fee(0.50, 10, multiplier=0.5) == 0.09


def test_bet_rule_buys_only_with_edge_after_fees():
    cfg = kalshi.load_config(REPO_ROOT / "config" / "kalshi_paper.json")
    prices = kalshi.market_prices(market("A", "E", bid=0.40, ask=0.44))
    yes = kalshi.decide_bet(0.62, prices, cfg)
    assert yes["side"] == "yes" and yes["price"] == 0.44 and yes["fee"] == 0.18 and yes["stake"] == pytest.approx(4.58)
    assert yes["edge_per_contract"] == pytest.approx(0.62 - 0.44 - 0.018)
    no = kalshi.decide_bet(0.30, prices, cfg)
    assert no["side"] == "no" and no["price"] == 0.60
    assert kalshi.decide_bet(0.47, prices, cfg) is None       # inside the spread plus fees
    assert kalshi.decide_bet(0.49, prices, cfg) is None


def test_paper_profit_after_fees():
    bet = {"side": "yes", "price": 0.44, "contracts": 10, "fee": 0.18}
    assert kalshi.settle_pnl(bet, "yes") == pytest.approx(10 - 4.4 - 0.18)
    assert kalshi.settle_pnl(bet, "no") == pytest.approx(-4.58)


# ----------------------------------------------------------------------- selection


def test_filters_keep_only_liquid_binary_markets_closing_in_the_window():
    cfg = kalshi.load_config(REPO_ROOT / "config" / "kalshi_paper.json")
    ok = event("E1", [])
    assert kalshi.eligible(ok, market("A", "E1"), cfg, NOW)
    assert not kalshi.eligible(event("E2", [], category="Sports"), market("A", "E2"), cfg, NOW)
    assert not kalshi.eligible(ok, market("A", "E1", days=0.5), cfg, NOW)
    assert not kalshi.eligible(ok, market("A", "E1", days=30), cfg, NOW)
    assert not kalshi.eligible(ok, market("A", "E1", bid=0.30, ask=0.40), cfg, NOW)    # wide spread
    assert not kalshi.eligible(ok, market("A", "E1", bid=0.02, ask=0.04), cfg, NOW)    # near certain
    assert not kalshi.eligible(ok, market("A", "E1", volume=100), cfg, NOW)
    assert not kalshi.eligible(ok, market("A", "E1", mtype="scalar"), cfg, NOW)
    assert not kalshi.eligible(ok, market("A", "E1", status="closed"), cfg, NOW)


def test_one_market_per_event_across_pages_then_soonest_first():
    cfg = kalshi.load_config(REPO_ROOT / "config" / "kalshi_paper.json")
    pages = [
        [event("E1", [market("E1-A", "E1", bid=0.10, ask=0.14), market("E1-B", "E1", bid=0.46, ask=0.50)]),
         event("SPORT-2", [market("SPORT-2-A", "SPORT-2", days=2)], category="Sports")],
        [event("E3", [market("E3-A", "E3", days=2)]), event("E4", [market("E4-A", "E4", days=9)])],
    ]
    api = FakeApi(pages)
    stats: dict = {}
    found = kalshi.list_candidates(cfg, NOW, api, stats)
    assert sorted(m["ticker"] for _e, m in found) == ["E1-B", "E3-A", "E4-A"]
    assert stats == {"rejected": {"category": 1}, "excluded_series": 1, "pages": 2, "markets": 5, "eligible_events": 3}
    picked = kalshi.choose(found, done_tickers={"E4-A"}, done_events={"E1"}, limit=5)
    assert [m["ticker"] for _e, m in picked] == ["E3-A"]
    assert [m["ticker"] for _e, m in kalshi.choose(found, set(), set(), 2)] == ["E3-A", "E1-B"]
    enriched = kalshi.enrich(kalshi.choose(found, set(), set(), 3), cfg, api)
    assert [(e["title"], e["category"]) for e, _m in enriched][0] == ("Event E3", "Politics")


def test_events_found_in_a_left_out_category_are_dropped_when_enriched():
    cfg = kalshi.load_config(REPO_ROOT / "config" / "kalshi_paper.json")
    # a sports event whose series the category list missed
    e = event("ODD-1", [market("ODD-1-A", "ODD-1", days=2)], category="Sports", series="ODDSERIES")
    api = FakeApi([[e]])
    api.events["ODD-1"]["series_ticker"] = "ODDSERIES"
    stub = ({"event_ticker": "ODD-1", "series_ticker": "ODD"}, e["markets"][0])
    assert kalshi.enrich([stub], cfg, api) == []


def test_questions_never_show_the_market_price():
    pytest.importorskip("pydantic")
    e = event("KXTEST-1", [])
    m = market("KXTEST-1-A", "KXTEST-1", bid=0.37, ask=0.41)

    class BinaryQuestion(SimpleNamespace):
        pass

    import sys
    sys.modules["forecasting_tools"].BinaryQuestion = BinaryQuestion
    q = kalshi.make_question(e, m)
    text = " ".join(str(v) for v in vars(q).values())
    assert "0.37" not in text and "0.41" not in text and "37" not in text.replace("KXTEST", "")
    assert q.resolution_criteria == m["rules_primary"] and q.question_text.startswith("Event KXTEST-1")


# ----------------------------------------------------------------------- whole runs


def test_a_run_forecasts_records_paper_bets_and_measures_cost(workspace):
    pages = [[event("E1", [market("E1-A", "E1", days=2)]), event("E2", [market("E2-A", "E2", days=3)]),
              event("E3", [market("E3-A", "E3", days=4)])]]
    api = FakeApi(pages, usage=(1.00, 1.35))
    bot = FakeBot({"E1-A": 0.70, "E2-A": 0.45})
    assert workspace.run(api, bot) == 0
    rows = workspace.rows("forecasts")
    assert [r["ticker"] for r in rows] == ["E1-A", "E2-A"]          # two per run, soonest first
    assert rows[0]["bet"]["side"] == "yes" and rows[1]["bet"] is None
    assert rows[0]["prices"]["mid"] == pytest.approx(0.42)
    (run,) = workspace.rows("runs")
    assert run["forecast"] == 2 and run["cost_usd"] == pytest.approx(0.35) and run["reason"] == "ok"
    summary = (workspace.folder / "summary.md").read_text()
    assert "Markets forecast: 2" in summary and "of the $15 cap" in summary
    assert not any("/portfolio" in c or "/orders" in c for c in api.calls)


def test_resolved_markets_are_settled_and_scored_against_the_market(workspace):
    pages = [[event("E1", [market("E1-A", "E1", days=2)]), event("E2", [market("E2-A", "E2", days=3)])]]
    workspace.run(FakeApi(pages), FakeBot({"E1-A": 0.70, "E2-A": 0.20}))
    later = NOW + timedelta(days=4)
    settled = {"E1-A": {"status": "finalized", "result": "yes"}, "E2-A": {"status": "settled", "result": "yes"}}
    workspace.write(enabled=False)
    workspace.run(FakeApi([[]], settled=settled), FakeBot({}), now=later)
    rows = {r["ticker"]: r for r in workspace.rows("settlements")}
    assert rows["E1-A"]["pnl"] == pytest.approx(10 - 4.4 - 0.18)        # yes at 0.44, won
    assert rows["E2-A"]["pnl"] == pytest.approx(-(0.60 * 10 + 0.17))    # no at 0.60, lost
    assert rows["E1-A"]["brier_bot"] == pytest.approx(0.09) and rows["E1-A"]["brier_market"] == pytest.approx(0.3364)
    s = json.loads((workspace.folder / "summary.json").read_text())
    assert s["markets_resolved"] == 2 and s["paper_bets_resolved"] == 2 and s["paper_bets_won"] == 1
    assert s["paper_pnl_usd"] == pytest.approx(5.42 - 6.17, abs=0.01)
    # settling again finds nothing new
    workspace.run(FakeApi([[]], settled=settled), FakeBot({}), now=later + timedelta(hours=3))
    assert len(workspace.rows("settlements")) == 2


def test_caps_stop_new_forecasts(workspace):
    pages = [[event(f"E{i}", [market(f"E{i}-A", f"E{i}", days=2 + i / 10)]) for i in range(10)]]
    bot = FakeBot({})
    for hour in range(5):  # 2 a run, 6 a day
        workspace.run(FakeApi(pages, usage=(1.0, 1.1)), bot, now=NOW + timedelta(hours=hour))
    assert len(workspace.rows("forecasts")) == 6
    assert workspace.rows("runs")[-1]["reason"] == "daily market limit reached"
    assert sum(r.get("cost_usd") or 0 for r in workspace.rows("runs")) == pytest.approx(0.3)
    workspace.write(budget_usd=0.3)
    workspace.run(FakeApi(pages, usage=(1.0, 1.1)), bot, now=NOW + timedelta(days=1))
    assert workspace.rows("runs")[-1]["reason"].startswith("budget used")
    workspace.write(last_open_date="2026-11-28")
    workspace.run(FakeApi(pages), bot, now=NOW + timedelta(days=2))
    assert workspace.rows("runs")[-1]["reason"] == "no new markets after 2026-11-28"
    assert len(workspace.rows("forecasts")) == 6


def test_failures_are_recorded_without_secrets(workspace):
    pages = [[event("E1", [market("E1-A", "E1", days=2)]), event("E2", [market("E2-A", "E2", days=3)])]]
    bot = FakeBot({"E1-A": RuntimeError("401 for key sk-or-test-key"), "E2-A": 0.5})
    workspace.run(FakeApi(pages), bot)
    (run,) = workspace.rows("runs")
    assert run["forecast"] == 1 and run["failed"] == 1
    assert "sk-or-test-key" not in json.dumps(run) and "[hidden]" in run["errors"][0]


def test_quiet_runs_do_not_pile_up_records(workspace):
    workspace.write(enabled=False)
    for hour in range(4):
        workspace.run(FakeApi([[]]), FakeBot({}), now=NOW + timedelta(hours=hour))
    assert [r["reason"] for r in workspace.rows("runs")] == ["switched off in config"]


# ----------------------------------------------------------------------- the tournament bot's cost ratio


def test_e5_spend_between_tournament_runs_is_taken_out_of_their_cost():
    runs = [
        {"kind": "run", "ts": "2026-11-29T10:00:00+00:00", "questions_attempted": 6, "raw_est_total_usd": 2.0, "usage_before": 0.0},
        {"kind": "run", "ts": "2026-11-29T12:00:00+00:00", "questions_attempted": 6, "raw_est_total_usd": 2.0, "usage_before": 1.5},
        {"kind": "run", "ts": "2026-11-29T14:00:00+00:00", "questions_attempted": 6, "raw_est_total_usd": 2.0, "usage_before": 2.0},
    ]
    external = [{"kind": "external", "ts": "2026-11-29T11:00:00+00:00", "cost_usd": 0.7}]
    assert guard.observed_cost_ratio(runs) == pytest.approx(2.0 / 4.0)
    assert guard.observed_cost_ratio(runs + external) == pytest.approx(1.3 / 4.0)


def test_tournament_bot_reads_e5_spend_from_its_records(tmp_path):
    import agent_bot

    folder = tmp_path / "records"
    guard.append_record(folder / "kalshi" / "runs.jsonl", {"kind": "run", "ts": "2026-11-29T11:00:00+00:00", "cost_usd": 0.7})
    guard.append_record(folder / "kalshi" / "runs.jsonl", {"kind": "run", "ts": "2026-11-29T14:00:00+00:00", "reason": "switched off in config"})
    assert agent_bot.external_spend(folder / "runs.jsonl") == [{"kind": "external", "ts": "2026-11-29T11:00:00+00:00", "cost_usd": 0.7}]
    assert agent_bot.external_spend(tmp_path / "nowhere" / "runs.jsonl") == []


def test_switched_off_job_still_runs_until_every_bet_settles():
    import datetime as dt, importlib.util
    spec = importlib.util.spec_from_file_location("needs", REPO_ROOT / ".github" / "kalshi_needs_run.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    off = {"enabled": False, "last_open_date": "2026-12-21"}
    f = [{"ticker": "A"}, {"ticker": "B"}]
    day = dt.date(2026, 12, 20)
    assert m.needs_run({**off, "enabled": True}, [], [], day)
    assert m.needs_run(off, f, [{"ticker": "A"}], day)                      # B still open: keep settling
    assert not m.needs_run(off, f, [{"ticker": "A"}, {"ticker": "B"}], day)  # all settled: idle
    assert not m.needs_run(off, f, [{"ticker": "A"}], dt.date(2027, 2, 5))   # 45 days after the last open day: give up
    shipped = json.loads((REPO_ROOT / ".github" / "workflows" / "kalshi_paper.yaml").read_text().count("kalshi_needs_run.py") and "1" or "0")
    assert shipped == 1
