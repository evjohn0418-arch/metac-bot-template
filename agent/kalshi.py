"""E5: paper trading on Kalshi with the forecasting bot. No account, no orders, no money at stake.

Each run:
1. Settles earlier paper bets whose markets have resolved (Kalshi's public market data).
2. Picks a few open Kalshi markets, forecasts them with the same model panel as the
   tournament bot (the market price is never shown to the models), and records the bet a
   fixed rule would have made at the prices on screen, after Kalshi's taker fee.
3. Writes a summary: the bot's accuracy against the market's own price, and paper profit.

Model calls use the shared OpenRouter key. E5's spend is capped here (`budget_usd`); the
provider's prepaid credits remain the hard stop for everything on the key.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from agent import guard

API_BASE = "https://api.elections.kalshi.com/trade-api/v2"
REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "kalshi_paper.json"
BOT_CONFIG_PATH = REPO_ROOT / "config" / "bot_config.json"
RECORDS_DIR = REPO_ROOT / "records" / "kalshi"
SETTLED_STATUSES = {"finalized", "settled"}
TAKER_RATE = 0.07


# ----------------------------------------------------------------------- config


@dataclass(frozen=True)
class PaperConfig:
    enabled: bool
    budget_usd: float
    predictions_per_market: int
    max_markets_per_run: int
    max_markets_per_day: int
    last_open_date: date
    min_days_to_close: float
    max_days_to_close: float
    min_price: float
    max_price: float
    max_spread: float
    min_volume: float
    min_open_interest: float
    excluded_categories: tuple[str, ...]
    contracts_per_bet: int
    min_edge: float
    max_event_pages: int
    max_cost_per_run_usd: float
    tracked_cost_factor: float


def parse_config(raw: dict) -> PaperConfig:
    def num(key: str, low: float = 0.0, high: float = math.inf) -> float:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise guard.ConfigError(f"kalshi_paper: '{key}' must be a number from {low} to {high}")
        return float(value)

    def whole(key: str, low: int = 1) -> int:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise guard.ConfigError(f"kalshi_paper: '{key}' must be a whole number of at least {low}")
        return value

    try:
        last = date.fromisoformat(str(raw.get("last_open_date")))
    except ValueError as exc:
        raise guard.ConfigError("kalshi_paper: 'last_open_date' must be YYYY-MM-DD") from exc
    cfg = PaperConfig(
        enabled=raw.get("enabled") is True,
        budget_usd=num("budget_usd", 0, 1000),
        predictions_per_market=whole("predictions_per_market"),
        max_markets_per_run=whole("max_markets_per_run"),
        max_markets_per_day=whole("max_markets_per_day"),
        last_open_date=last,
        min_days_to_close=num("min_days_to_close", 0, 365),
        max_days_to_close=num("max_days_to_close", 0, 365),
        min_price=num("min_price", 0, 1),
        max_price=num("max_price", 0, 1),
        max_spread=num("max_spread", 0, 1),
        min_volume=num("min_volume"),
        min_open_interest=num("min_open_interest"),
        excluded_categories=tuple(str(c) for c in raw.get("excluded_categories", [])),
        contracts_per_bet=whole("contracts_per_bet"),
        min_edge=num("min_edge", 0, 1),
        max_event_pages=whole("max_event_pages"),
        max_cost_per_run_usd=num("max_cost_per_run_usd", 0, 100),
        tracked_cost_factor=num("tracked_cost_factor", 0, 1),
    )
    if cfg.min_days_to_close >= cfg.max_days_to_close or cfg.min_price >= cfg.max_price:
        raise guard.ConfigError("kalshi_paper: each minimum must be below its maximum")
    return cfg


def load_config(path: str | Path = CONFIG_PATH) -> PaperConfig:
    return parse_config(json.loads(Path(path).read_text(encoding="utf-8")))


# ----------------------------------------------------------------------- Kalshi public data


def to_float(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def get_json(path: str, params: dict | None = None, opener: Callable[..., Any] | None = None,
             timeout: float = 20.0, retries: int = 2) -> dict:
    """GET a public Kalshi endpoint. Retries briefly on rate limits and server errors."""
    url = f"{API_BASE}{path}"
    if params:
        url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    for attempt in range(retries + 1):
        try:
            with (opener or urllib.request.urlopen)(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def market_prices(market: dict) -> dict:
    yes_bid, yes_ask = to_float(market.get("yes_bid_dollars")), to_float(market.get("yes_ask_dollars"))
    no_bid, no_ask = to_float(market.get("no_bid_dollars")), to_float(market.get("no_ask_dollars"))
    if no_ask is None and yes_bid is not None:
        no_ask = round(1 - yes_bid, 4)
    if no_bid is None and yes_ask is not None:
        no_bid = round(1 - yes_ask, 4)
    mid = (yes_bid + yes_ask) / 2 if yes_bid is not None and yes_ask is not None else None
    return {"yes_bid": yes_bid, "yes_ask": yes_ask, "no_bid": no_bid, "no_ask": no_ask, "mid": mid}


def rejection(event: dict, market: dict, cfg: PaperConfig, now: datetime) -> str | None:
    """Why a market is left out, or None if it qualifies."""
    if event.get("category") in cfg.excluded_categories:
        return "category"
    if market.get("market_type") != "binary" or market.get("status") not in ("active", "open"):
        return "not an open binary market"
    closes = guard.parse_time(market.get("close_time"))
    if closes is None:
        return "no close time"
    days = (closes - now).total_seconds() / 86400
    if days < cfg.min_days_to_close:
        return "closes too soon"
    if days > cfg.max_days_to_close:
        return "closes too late"
    p = market_prices(market)
    if None in (p["yes_bid"], p["yes_ask"], p["mid"]):
        return "no prices"
    if p["yes_ask"] - p["yes_bid"] > cfg.max_spread + 1e-9:
        return "spread too wide"
    if not cfg.min_price <= p["mid"] <= cfg.max_price:
        return "price near certain"
    if (to_float(market.get("volume_fp")) or 0.0) < cfg.min_volume:
        return "low volume"
    if (to_float(market.get("open_interest_fp")) or 0.0) < cfg.min_open_interest:
        return "low open interest"
    return None


def eligible(event: dict, market: dict, cfg: PaperConfig, now: datetime) -> bool:
    return rejection(event, market, cfg, now) is None


def excluded_series(cfg: PaperConfig, opener: Callable[..., Any] | None = None) -> set[str]:
    """Series tickers in the left-out categories (markets carry no category of their own)."""
    tickers: set[str] = set()
    for category in cfg.excluded_categories:
        for series in get_json("/series", {"category": category}, opener, timeout=60).get("series") or []:
            if series.get("ticker"):
                tickers.add(str(series["ticker"]))
    return tickers


def series_of(event_ticker: str | None) -> str:
    return str(event_ticker or "").split("-")[0]


def list_candidates(cfg: PaperConfig, now: datetime, opener: Callable[..., Any] | None = None,
                    stats: dict | None = None) -> list[tuple[dict, dict]]:
    """Markets closing inside the window, filtered; at most one per event (the one priced nearest 50%).

    Returns (event stub, market) pairs; `enrich` fetches the event's title and category later.
    `stats`, if given, collects how many markets were scanned and why markets were left out.
    """
    stats = stats if stats is not None else {}
    reasons: dict = stats.setdefault("rejected", {})
    skip_series = excluded_series(cfg, opener)
    stats["excluded_series"] = len(skip_series)
    window = {
        "min_close_ts": int((now + timedelta(days=cfg.min_days_to_close)).timestamp()),
        "max_close_ts": int((now + timedelta(days=cfg.max_days_to_close)).timestamp()),
        "mve_filter": "exclude",
        "limit": 1000,
    }
    best: dict[str, dict] = {}
    cursor = None
    for _ in range(cfg.max_event_pages):
        page = get_json("/markets", {**window, "cursor": cursor}, opener, timeout=60)
        markets = page.get("markets") or []
        stats["pages"] = stats.get("pages", 0) + 1
        for m in markets:
            stats["markets"] = stats.get("markets", 0) + 1
            event_ticker = m.get("event_ticker")
            stub = {"event_ticker": event_ticker, "series_ticker": series_of(event_ticker)}
            why = "category" if stub["series_ticker"] in skip_series else rejection(stub, m, cfg, now)
            if why is not None:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            current = best.get(event_ticker)
            if current is None or abs(market_prices(m)["mid"] - 0.5) < abs(market_prices(current)["mid"] - 0.5):
                best[event_ticker] = m
        cursor = page.get("cursor")
        if not cursor or not markets:
            break
    stats["eligible_events"] = len(best)
    return [({"event_ticker": t, "series_ticker": series_of(t)}, m) for t, m in best.items()]


def enrich(picked: Sequence[tuple[dict, dict]], cfg: PaperConfig, opener: Callable[..., Any] | None = None) -> list[tuple[dict, dict]]:
    """Fetch each picked market's event for its title and category; drop any in a left-out category."""
    out = []
    for stub, market in picked:
        try:
            event = get_json(f"/events/{urllib.parse.quote(stub['event_ticker'])}", None, opener).get("event") or {}
        except (urllib.error.URLError, TimeoutError, ValueError):
            continue
        event = {**stub, **{k: v for k, v in event.items() if k != "markets"}}
        if event.get("category") in cfg.excluded_categories:
            continue
        out.append((event, market))
    return out


def choose(candidates: Sequence[tuple[dict, dict]], done_tickers: set, done_events: set, limit: int) -> list[tuple[dict, dict]]:
    """Markets not forecast before, one per event, soonest to close first."""
    fresh = [
        (e, m) for e, m in candidates
        if m.get("ticker") not in done_tickers and (e.get("event_ticker") or m.get("event_ticker")) not in done_events
    ]
    fresh.sort(key=lambda em: (guard.parse_time(em[1].get("close_time")) or datetime.max.replace(tzinfo=timezone.utc), em[1].get("ticker", "")))
    return fresh[: max(limit, 0)]


# ----------------------------------------------------------------------- the paper bet


def taker_fee(price: float, contracts: int, multiplier: float = 1.0) -> float:
    """Kalshi's general taker fee, rounded up to the cent: 0.07 x C x P x (1 - P), times the series multiplier."""
    raw = TAKER_RATE * multiplier * contracts * price * (1 - price)
    return math.ceil(round(raw * 100, 6)) / 100


def decide_bet(p: float, prices: dict, cfg: PaperConfig, fee_multiplier: float = 1.0) -> dict | None:
    """The bet a fixed rule makes: buy the side whose expected value per contract, after fees, beats min_edge."""
    options = []
    for side, prob, ask in (("yes", p, prices.get("yes_ask")), ("no", 1 - p, prices.get("no_ask"))):
        if ask is None or not 0 < ask < 1:
            continue
        fee = taker_fee(ask, cfg.contracts_per_bet, fee_multiplier)
        edge = prob - ask - fee / cfg.contracts_per_bet
        options.append((edge, side, ask, fee))
    if not options:
        return None
    edge, side, ask, fee = max(options)
    if edge < cfg.min_edge:
        return None
    return {"side": side, "price": ask, "contracts": cfg.contracts_per_bet, "fee": fee,
            "stake": round(ask * cfg.contracts_per_bet + fee, 4), "edge_per_contract": round(edge, 4)}


def settle_pnl(bet: dict, result: str) -> float:
    won = bet["side"] == result
    return round((bet["contracts"] if won else 0.0) - bet["price"] * bet["contracts"] - bet["fee"], 4)


def brier(p: float, outcome: int) -> float:
    return (p - outcome) ** 2


# ----------------------------------------------------------------------- records


def read_jsonl(path: Path) -> list[dict]:
    return guard.read_records(path)


def settle_open(forecasts: Sequence[dict], settled: Sequence[dict], now: datetime,
                opener: Callable[..., Any] | None = None, limit: int = 200) -> list[dict]:
    """Look up markets whose close time has passed and that are not yet settled in the records."""
    done = {s["ticker"] for s in settled}
    due = [f for f in forecasts if f["ticker"] not in done and (guard.parse_time(f.get("close_time")) or now) <= now]
    new: list[dict] = []
    for f in due[:limit]:
        try:
            market = get_json(f"/markets/{urllib.parse.quote(f['ticker'])}", None, opener).get("market") or {}
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"Could not look up {f['ticker']}: {type(exc).__name__}")
            continue
        result = str(market.get("result") or "").lower()
        if market.get("status") not in SETTLED_STATUSES or result not in ("yes", "no"):
            continue
        outcome = 1 if result == "yes" else 0
        row = {"kind": "settlement", "ts": now.isoformat(timespec="seconds"), "ticker": f["ticker"], "result": result,
               "brier_bot": round(brier(f["p"], outcome), 5),
               "brier_market": round(brier(f["prices"]["mid"], outcome), 5) if f["prices"].get("mid") is not None else None,
               "pnl": settle_pnl(f["bet"], result) if f.get("bet") else None}
        new.append(row)
    return new


def summarize(forecasts: Sequence[dict], settlements: Sequence[dict], runs: Sequence[dict]) -> dict:
    by_ticker = {f["ticker"]: f for f in forecasts}
    resolved = [s for s in settlements if s["ticker"] in by_ticker]
    bets = [f for f in forecasts if f.get("bet")]
    settled_bets = [s for s in resolved if s.get("pnl") is not None]
    staked = sum(by_ticker[s["ticker"]]["bet"]["stake"] for s in settled_bets)
    pnl = sum(s["pnl"] for s in settled_bets)
    with_market = [s for s in resolved if s.get("brier_market") is not None]
    return {
        "markets_forecast": len(forecasts),
        "markets_resolved": len(resolved),
        "brier_bot": round(sum(s["brier_bot"] for s in with_market) / len(with_market), 4) if with_market else None,
        "brier_market": round(sum(s["brier_market"] for s in with_market) / len(with_market), 4) if with_market else None,
        "paper_bets": len(bets),
        "paper_bets_resolved": len(settled_bets),
        "paper_bets_won": sum(1 for s in settled_bets if s["pnl"] > 0),
        "paper_staked_usd": round(staked, 2),
        "paper_pnl_usd": round(pnl, 2),
        "paper_roi_pct": round(100 * pnl / staked, 1) if staked else None,
        "model_spend_usd": round(sum(r.get("cost_usd") or 0.0 for r in runs), 4),
    }


def summary_markdown(s: dict, cfg: PaperConfig, generated: str) -> str:
    def show(value, suffix=""):
        return "n/a" if value is None else f"{value}{suffix}"

    lines = [
        "# E5: Kalshi paper trading", "", f"generated {generated}", "",
        "Paper only: no account, no orders, no money at stake. Lower Brier is better.", "",
        f"- Markets forecast: {s['markets_forecast']}, resolved: {s['markets_resolved']}",
        f"- Brier score, bot: {show(s['brier_bot'])}; market price at the time: {show(s['brier_market'])}",
        f"- Paper bets: {s['paper_bets']}, resolved: {s['paper_bets_resolved']}, won: {s['paper_bets_won']}",
        f"- Paper staked: ${s['paper_staked_usd']}, paper profit after fees: ${s['paper_pnl_usd']} ({show(s['paper_roi_pct'], '%')})",
        f"- Model spend: ${s['model_spend_usd']} of the ${cfg.budget_usd:g} cap",
        "",
        f"Stop rule: paper profit after fees below zero once 40 or more markets have resolved.",
    ]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------- forecasting


def make_question(event: dict, market: dict):
    """A framework question for one Kalshi market. Prices are left out so the models forecast blind."""
    from forecasting_tools import BinaryQuestion

    sub = market.get("yes_sub_title") or market.get("subtitle") or ""
    title = event.get("title") or market.get("title") or market.get("ticker")
    text = f"{title} — {sub}" if sub and sub not in title else title
    closes = guard.parse_time(market.get("close_time"))
    background = " ".join(x for x in [
        event.get("sub_title") or "",
        f"Market title: {market.get('title')}." if market.get("title") else "",
        f"The market closes {closes:%Y-%m-%d %H:%M} UTC." if closes else "",
    ] if x)
    return BinaryQuestion(
        question_text=text,
        resolution_criteria=market.get("rules_primary") or "",
        fine_print=market.get("rules_secondary") or "",
        background_info=background,
        page_url=f"https://kalshi.com/markets/{(event.get('series_ticker') or '').lower()}",
        close_time=closes,
    )


def fee_multiplier(series_ticker: str | None, opener: Callable[..., Any] | None, cache: dict) -> float:
    if not series_ticker:
        return 1.0
    if series_ticker not in cache:
        try:
            series = get_json(f"/series/{urllib.parse.quote(series_ticker)}", None, opener).get("series") or {}
            cache[series_ticker] = to_float(series.get("fee_multiplier")) or 1.0
        except (urllib.error.URLError, TimeoutError, ValueError):
            cache[series_ticker] = 1.0
    return cache[series_ticker]


def run(argv: list[str] | None = None, now: datetime | None = None, opener: Callable[..., Any] | None = None,
        bot_factory: Callable[..., Any] | None = None, question_factory: Callable[..., Any] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E5: Kalshi paper trading")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--bot-config", default=str(BOT_CONFIG_PATH))
    parser.add_argument("--records", default=str(RECORDS_DIR))
    args = parser.parse_args(argv)
    now = now or datetime.now(timezone.utc)
    cfg = load_config(args.config)
    bot_cfg = guard.load_config(args.bot_config)
    folder = Path(args.records)
    forecasts_path, settle_path, runs_path = folder / "forecasts.jsonl", folder / "settlements.jsonl", folder / "runs.jsonl"
    forecasts, settlements, runs = read_jsonl(forecasts_path), read_jsonl(settle_path), read_jsonl(runs_path)

    # 1. settle (free)
    newly_settled = settle_open(forecasts, settlements, now, opener)
    for row in newly_settled:
        guard.append_record(settle_path, row)
        settlements.append(row)

    # 2. forecast, inside the switches and caps
    reason = None
    spent = sum(r.get("cost_usd") or 0.0 for r in runs)
    today = [f for f in forecasts if str(f.get("ts", "")).startswith(now.date().isoformat())]
    slots = min(cfg.max_markets_per_run, cfg.max_markets_per_day - len(today))
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip() or None
    if not cfg.enabled:
        reason = "switched off in config"
    elif now.date() > cfg.last_open_date:
        reason = f"no new markets after {cfg.last_open_date}"
    elif spent >= cfg.budget_usd:
        reason = f"budget used: ${spent:.2f} of ${cfg.budget_usd:g}"
    elif slots <= 0:
        reason = "daily market limit reached"
    elif not api_key:
        reason = "no OPENROUTER_API_KEY"

    new_rows: list[dict] = []
    record: dict = {"kind": "run", "ts": now.isoformat(timespec="seconds"), "settled_now": len(newly_settled)}
    if reason is None:
        scan: dict = {}
        shortlist = choose(list_candidates(cfg, now, opener, scan), {f["ticker"] for f in forecasts},
                           {f.get("event_ticker") for f in forecasts}, slots * 3)
        picked = enrich(shortlist, cfg, opener)[:slots]
        record["scan"] = scan
        if not picked:
            reason = "no eligible market"
        else:
            make_q = question_factory or make_question
            questions = [make_q(e, m) for e, m in picked]
            build = bot_factory or (lambda: __import__("agent_bot").build_bot(
                bot_cfg, predictions=cfg.predictions_per_market, publish=False, skip_forecasted=False))
            bot = build()
            before = guard.fetch_openrouter_balance(api_key, opener, funded_usd=bot_cfg.funded_usd)
            from forecasting_tools import MonetaryCostManager

            with MonetaryCostManager(cfg.max_cost_per_run_usd) as cost_manager:
                reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
                tracked = cost_manager.current_usage
            after = guard.fetch_openrouter_balance(api_key, opener, funded_usd=bot_cfg.funded_usd)
            provider = None
            if before.usage is not None and after.usage is not None:
                provider = max(after.usage - before.usage, 0.0)
            cost = max(provider or 0.0, (tracked or 0.0) * cfg.tracked_cost_factor)
            cache: dict = {}
            errors = []
            for (event, market), question, report in zip(picked, questions, reports):
                if isinstance(report, BaseException) or getattr(report, "prediction", None) is None:
                    errors.append(guard.scrub(f"{market.get('ticker')}: {report}", [api_key])[:300])
                    continue
                p = min(max(float(report.prediction), 0.001), 0.999)
                prices = market_prices(market)
                bet = decide_bet(p, prices, cfg, fee_multiplier(event.get("series_ticker"), opener, cache))
                row = {"kind": "forecast", "ts": now.isoformat(timespec="seconds"), "ticker": market.get("ticker"),
                       "event_ticker": event.get("event_ticker") or market.get("event_ticker"),
                       "series_ticker": event.get("series_ticker"), "category": event.get("category"),
                       "question": getattr(question, "question_text", None),
                       "close_time": market.get("close_time"), "p": round(p, 4), "prices": prices, "bet": bet}
                guard.append_record(forecasts_path, row)
                new_rows.append(row)
            record.update(markets=len(picked), forecast=len(new_rows), failed=len(picked) - len(new_rows),
                          usage_before=before.usage, usage_after=after.usage, provider_cost_usd=provider,
                          tracked_cost_usd=tracked, cost_usd=round(cost, 4), errors=errors)
    record["reason"] = reason or "ok"
    if "scan" in record:
        print(f"Scan: {json.dumps(record['scan'], sort_keys=True)}")
    if reason is None or newly_settled or "scan" in record or not runs or runs[-1].get("reason") != record["reason"]:
        guard.append_record(runs_path, record)
        runs.append(record)

    summary = summarize(forecasts + new_rows, settlements, runs)
    generated = now.isoformat(timespec="seconds")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps({"generated": generated, **summary}, indent=2))
    (folder / "summary.md").write_text(summary_markdown(summary, cfg, generated))
    print(summary_markdown(summary, cfg, generated))
    print(f"Run: {record['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
