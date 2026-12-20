"""Exit 0 if the E5 job has work: new markets switched on, or recorded markets not yet settled.
Settling stops being attempted 45 days after the last day new markets could open."""
import datetime as dt, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def rows(name):
    path = ROOT / "records" / "kalshi" / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def needs_run(cfg, forecasts, settlements, today):
    if cfg.get("enabled") is True:
        return True
    last_open = dt.date.fromisoformat(str(cfg.get("last_open_date", "1970-01-01")))
    if today > last_open + dt.timedelta(days=45):
        return False
    settled = {r.get("ticker") for r in settlements}
    return any(f.get("ticker") not in settled for f in forecasts)


if __name__ == "__main__":
    cfg = json.loads((ROOT / "config" / "kalshi_paper.json").read_text())
    ok = needs_run(cfg, rows("forecasts"), rows("settlements"), dt.datetime.now(dt.timezone.utc).date())
    sys.exit(0 if ok else 1)
