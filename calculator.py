#!/usr/bin/env python3
"""Cost calculator for transcription, embeddings and RAG pipelines on any
OpenAI-compatible endpoint.

Standard library only, Python 3.9+. Run ``python calculator.py --help``.

Every number is an estimate. The built-in rates are dated RATES_DATE below;
replace them with your own through ``--rates FILE`` or fetch them from a
``/v1/models`` endpoint with ``--endpoint URL`` / ``--base-url URL``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_HALF_EVEN

DISCLOSURE = (
    "Disclosure: Maintained by NexRoute (https://nexroute.run). "
    "Every number here can be replaced with your own rates."
)

RATES_DATE = "2026-12-31"
DEFAULT_MINIMUM_SECONDS = Decimal("6")
DEFAULT_TOKENS_PER_WORD = Decimal("1.33")
TOKENS_PER_UNIT = Decimal(1_000_000)
CENT = Decimal("0.000000000001")  # amounts are shown to 12 decimal places
MIN_SHOWN_DECIMALS = 6

AUDIO_RATES = {
    "whisper-large-v3-turbo": Decimal("0.000079"),
    "whisper": Decimal("0.00018"),
    "nova-3": Decimal("0.00172"),
}
EMBEDDING_RATES = {
    "bge-base-en-v1.5": Decimal("0.002"),
    "bge-m3": Decimal("0.004"),
}
CHAT_RATES = {
    "granite-4.0-h-micro": (Decimal("0.0046365"), Decimal("0.0305454")),
}

# tier name -> (tokens a day, requests a day); both models are free in it
FREE_TIERS = {"base": (10_000, 20), "telegram": (30_000, 60)}
FREE_MODELS = frozenset({"bge-base-en-v1.5", "granite-4.0-h-micro"})
TELEGRAM_CREDIT = Decimal("0.30")

KINDS = ("audio", "embeddings", "chat", "images")
SUPPORTED_UNITS = {"audio": "per_minute", "embeddings": "per_1m_tokens",
                   "chat": "per_1m_tokens", "images": "per_image"}


class RatesError(ValueError):
    """A rates file or endpoint response that cannot be used."""


def _decimal(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise RatesError(f"{what}: expected a non-negative number, got {type(value).__name__}")
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise RatesError(f"{what}: {value!r} is not a number") from None
    if not number.is_finite() or number < 0:
        raise RatesError(f"{what}: expected a non-negative finite number, got {value!r}")
    return number


def _pick(spec, *names, what):
    for name in names:
        if name in spec:
            return spec[name]
    raise RatesError(f"{what}: missing '{names[0]}'")


class Rates:
    """Prices per kind; a model id maps to a dict of Decimal prices plus 'source'."""

    def __init__(self):
        self.audio = {}
        self.embeddings = {}
        self.chat = {}
        self.images = {}
        self.skipped = 0
        self.sources = []
        self.labels = {}  # full source -> short label for the tables

    def apply_labels(self):
        for kind in KINDS:
            for price in getattr(self, kind).values():
                self.labels.setdefault(price["source"], "file")
                price["label"] = self.labels[price["source"]]
        return self

    @classmethod
    def built_in(cls):
        rates = cls()
        source = f"built-in rates as of {RATES_DATE}"
        rates.labels[source] = f"built-in {RATES_DATE}"
        for model_id, price in AUDIO_RATES.items():
            rates.audio[model_id] = {"per_minute": price,
                                     "minimum_seconds": DEFAULT_MINIMUM_SECONDS,
                                     "source": source}
        for model_id, price in EMBEDDING_RATES.items():
            rates.embeddings[model_id] = {"per_1m_tokens": price, "source": source}
        for model_id, (in_price, out_price) in CHAT_RATES.items():
            rates.chat[model_id] = {"input_per_1m": in_price, "output_per_1m": out_price,
                                    "source": source}
        rates.sources.append(source)
        return rates

    def load_file(self, path):
        with open(path, encoding="utf-8") as handle:
            try:
                obj = json.load(handle)
            except json.JSONDecodeError as exc:
                raise RatesError(f"{path}: not valid JSON ({exc.msg}, line {exc.lineno})") from None
        self.load_object(obj, f"file {path}")
        return self

    def load_object(self, obj, source):
        if not isinstance(obj, dict):
            raise RatesError("rates: expected a JSON object")
        unknown = sorted(set(obj) - set(KINDS) - {"models"})
        if unknown:
            raise RatesError(f"rates: unknown section(s): {', '.join(unknown)}")
        for kind in KINDS:
            section = obj.get(kind, {})
            if not isinstance(section, dict):
                raise RatesError(f"rates: '{kind}' must be an object of model id -> price")
            for model_id, spec in section.items():
                if not isinstance(spec, dict):
                    raise RatesError(f"rates: {kind}.{model_id} must be an object")
                what = f"rates: {kind}.{model_id}"
                if kind == "audio":
                    self.audio[model_id] = {
                        "per_minute": _decimal(_pick(spec, "per_minute", "per_minute_usd", what=what), what),
                        "minimum_seconds": _decimal(spec.get("minimum_seconds", DEFAULT_MINIMUM_SECONDS), what),
                        "source": source}
                elif kind == "embeddings":
                    self.embeddings[model_id] = {
                        "per_1m_tokens": _decimal(_pick(spec, "per_1m_tokens", "input_per_1m_usd", what=what), what),
                        "source": source}
                elif kind == "chat":
                    self.chat[model_id] = {
                        "input_per_1m": _decimal(_pick(spec, "input_per_1m_tokens", "input_per_1m_usd", what=what), what),
                        "output_per_1m": _decimal(_pick(spec, "output_per_1m_tokens", "output_per_1m_usd", what=what), what),
                        "source": source}
                else:
                    self.images[model_id] = {
                        "per_image": _decimal(_pick(spec, "per_image", "per_image_usd", what=what), what),
                        "source": source}
        if "models" in obj:
            self.parse_catalog(obj["models"], source)
        if source not in self.sources:
            self.sources.append(source)
        return self

    def parse_catalog(self, payload, source, label="live"):
        """Read an OpenAI-compatible ``/v1/models`` response (object with 'data', or a list)."""
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            entries = payload["data"]
        elif isinstance(payload, list):
            entries = payload
        else:
            raise RatesError("catalog: expected {'data': [...]} or a list of models")
        for entry in entries:
            if not self._parse_entry(entry, source):
                self.skipped += 1
        self.labels.setdefault(source, label)
        if source not in self.sources:
            self.sources.append(source)
        return self

    def _parse_entry(self, entry, source):
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            return False
        pricing = entry.get("pricing")
        if not isinstance(pricing, dict):
            return False
        unit = pricing.get("unit")
        model_id = entry["id"]
        what = f"catalog: model {model_id}"
        try:
            model_type = entry.get("type")
            if unit == "per_minute":
                kind = "audio"
            elif unit == "per_image":
                kind = "images"
            elif unit == "per_1m_tokens":
                if model_type == "embedding" or "output_per_1m_usd" not in pricing:
                    kind = "embeddings"
                else:
                    kind = "chat"
            else:
                return False
            if kind == "audio":
                price = {"per_minute": _decimal(_pick(pricing, "per_minute_usd", what=what), what),
                         "minimum_seconds": _decimal(
                             pricing.get("minimum_seconds", DEFAULT_MINIMUM_SECONDS), what)}
            elif kind == "embeddings":
                price = {"per_1m_tokens": _decimal(_pick(pricing, "input_per_1m_usd", what=what), what)}
            elif kind == "chat":
                price = {"input_per_1m": _decimal(_pick(pricing, "input_per_1m_usd", what=what), what),
                         "output_per_1m": _decimal(_pick(pricing, "output_per_1m_usd", what=what), what)}
            else:
                price = {"per_image": _decimal(_pick(pricing, "per_image_usd", what=what), what)}
        except RatesError:
            return False
        price["source"] = source
        getattr(self, kind)[model_id] = price
        return True

    def fetch(self, url, timeout):
        """Fetch live prices from ``url``; raises RatesError when it cannot."""
        request = urllib.request.Request(url, headers={
            "Accept": "application/json", "User-Agent": "audio-rag-cost-calculator"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read(10_000_000).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise RatesError(f"cannot fetch live prices: HTTP {exc.code} ({exc.reason})") from None
        except urllib.error.URLError as exc:
            raise RatesError(f"cannot fetch live prices: {exc.reason}") from None
        except (OSError, ValueError) as exc:
            raise RatesError(f"cannot fetch live prices: {exc}") from None
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RatesError(f"cannot fetch live prices: response is not JSON ({exc.msg})") from None
        fetched = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return self.parse_catalog(
            payload, f"live prices fetched {fetched}",
            f"live, fetched {fetched[:16].replace('T', ' ')} UTC")

    def dump(self):
        return {"audio": self.audio, "embeddings": self.embeddings,
                "chat": self.chat, "images": self.images, "skipped_models": self.skipped}


def resolve_endpoint(value):
    """Turn a base URL or an endpoint URL into the ``/v1/models`` URL."""
    if "://" not in value:
        raise RatesError("--endpoint/--base-url needs a full URL (https://...)")
    scheme = value.split("://", 1)[0]
    if scheme not in ("https", "http"):
        raise RatesError("--endpoint/--base-url supports only http and https URLs")
    url = value.rstrip("/")
    if url.endswith("/models"):
        return url
    if url.endswith("/v1"):
        return url + "/models"
    return url + "/v1/models"


def money(amount):
    """12 decimal places at most (half-even); never fewer than 6 decimals or 6 significant digits."""
    text = format(amount.quantize(CENT, rounding=ROUND_HALF_EVEN), "f")
    whole, fraction = text.split(".")
    fraction = fraction.rstrip("0")
    digits = (whole + fraction).lstrip("0")
    significant = len(digits)
    while len(fraction) < MIN_SHOWN_DECIMALS or (digits and significant < MIN_SHOWN_DECIMALS):
        fraction += "0"
        if digits:
            significant += 1
    return f"{whole}.{fraction}"


def billable_seconds(seconds, minimum):
    """Audio is billed per whole second, with a per-request minimum."""
    whole = Decimal(seconds).to_integral_value(rounding=ROUND_CEILING)
    return max(whole, Decimal(minimum))


def transcribe_costs(durations, audio_rates):
    """durations: seconds per request. Returns {model_id: (cost, billed_seconds)}."""
    result = {}
    for model_id, price in audio_rates.items():
        billed = sum((billable_seconds(s, price["minimum_seconds"]) for s in durations), Decimal(0))
        cost = (price["per_minute"] * billed / 60).quantize(CENT, rounding=ROUND_HALF_EVEN)
        result[model_id] = (cost, billed)
    return result


def embedding_cost(tokens, per_1m):
    return (per_1m * Decimal(tokens) / TOKENS_PER_UNIT).quantize(CENT, rounding=ROUND_HALF_EVEN)


def chat_cost(in_tokens, out_tokens, price):
    total = (price["input_per_1m"] * Decimal(in_tokens)
             + price["output_per_1m"] * Decimal(out_tokens)) / TOKENS_PER_UNIT
    return total.quantize(CENT, rounding=ROUND_HALF_EVEN)


def words_to_tokens(words, tokens_per_word=DEFAULT_TOKENS_PER_WORD):
    return int((Decimal(words) * tokens_per_word).to_integral_value(rounding=ROUND_CEILING))


def days_needed(tokens, requests, quota_tokens, quota_requests):
    """Whole days a job takes inside a daily quota (0 when there is nothing to do)."""
    return max(-(-tokens // quota_tokens), -(-requests // quota_requests))


def free_tier_days(model_id, tokens, requests):
    if model_id not in FREE_MODELS:
        return None
    return {tier: days_needed(tokens, requests, qt, qr)
            for tier, (qt, qr) in FREE_TIERS.items()}


def credit_coverage(model_id):
    """What the one-time credit buys with a model: ('hours', n) or ('tokens', n) or None."""
    if model_id in AUDIO_RATES:
        hours = TELEGRAM_CREDIT / (AUDIO_RATES[model_id] * 60)
        return "hours", hours.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
    if model_id in EMBEDDING_RATES:
        tokens = TELEGRAM_CREDIT / EMBEDDING_RATES[model_id] * TOKENS_PER_UNIT
        return "tokens", tokens.to_integral_value(rounding=ROUND_HALF_EVEN)
    return None


def unit_price(kind, price):
    if kind == "audio":
        return f"${money(price['per_minute'])} / min, {plain(price['minimum_seconds'])} s minimum"
    if kind == "embeddings":
        return f"${money(price['per_1m_tokens'])} / 1M input tokens"
    if kind == "chat":
        return f"${money(price['input_per_1m'])} in / ${money(price['output_per_1m'])} out per 1M"
    return f"${money(price['per_image'])} / image"


# ---------------------------------------------------------------- input parsing

def add_audio_args(parser):
    group = parser.add_argument_group("audio input")
    group.add_argument("--hours", type=float, help="total audio length in hours (one request unless --files-count)")
    group.add_argument("--minutes", type=float, help="total audio length in minutes (one request unless --files-count)")
    group.add_argument("--files", nargs="+", metavar="FILE",
                       help="audio files; needs --duration or --avg-seconds (names are not read)")
    group.add_argument("--duration", nargs="+", type=float, metavar="SEC",
                       help="duration of each --files entry in seconds (one value for all, or one per file)")
    group.add_argument("--avg-seconds", type=float, metavar="SEC", help="average duration of every --files entry")
    group.add_argument("--files-count", type=int, metavar="N",
                       help="split --hours/--minutes into N requests (default 1)")


def add_token_args(parser):
    group = parser.add_argument_group("embedding input")
    group.add_argument("--tokens", type=int, help="total input tokens")
    group.add_argument("--docs", type=int, help="number of documents (or chunks) to embed")
    group.add_argument("--tokens-per-doc", type=int, metavar="T", help="input tokens in one document")
    group.add_argument("--words", type=int, help="approximate with --tokens-per-word")
    group.add_argument("--tokens-per-word", type=float, default=float(DEFAULT_TOKENS_PER_WORD),
                       help="assumption for --words (default 1.33 tokens per word)")
    group.add_argument("--chunks-per-doc", type=int, default=1, metavar="C",
                       help="embeddings: pieces made of every document (default 1)")
    group.add_argument("--requests", type=int, help="API requests the job makes (default: one per chunk)")


def add_chat_args(parser):
    group = parser.add_argument_group("chat input")
    group.add_argument("--chat-tokens", type=int, metavar="IN", help="chat prompt tokens in total")
    group.add_argument("--chat-output-tokens", type=int, metavar="OUT", default=0,
                       help="chat completion tokens in total (default 0)")


def _positive(parser, value, name):
    if value is None:
        return None
    if not math.isfinite(value) or value <= 0:
        parser.error(f"{name} must be a positive number")
    return value


def _positive_int(parser, value, name, allow_zero=False):
    if value is None:
        return None
    if value < 0 or (value == 0 and not allow_zero):
        parser.error(f"{name} must be a {'non-negative' if allow_zero else 'positive'} integer")
    return value


def audio_durations(parser, args):
    """Seconds per request, or None when no audio input was given."""
    hours = _positive(parser, args.hours, "--hours")
    minutes = _positive(parser, args.minutes, "--minutes")
    if args.files:
        count = len(args.files)
        if args.duration and args.avg_seconds:
            parser.error("use either --duration or --avg-seconds, not both")
        if args.duration:
            values = [_positive(parser, v, "--duration") for v in args.duration]
            if len(values) == 1:
                values = values * count
            elif len(values) != count:
                parser.error(f"--duration: give one value or exactly {count} (one per file)")
            return [Decimal(str(v)) for v in values], args.files
        if args.avg_seconds is not None:
            avg = _positive(parser, args.avg_seconds, "--avg-seconds")
            return [Decimal(str(avg))] * count, args.files
        parser.error("--files needs --duration or --avg-seconds: file lengths are not read")
    total = None
    if hours is not None:
        total = hours * 3600
    if minutes is not None:
        total = minutes * 60 if total is None else total + minutes * 60
    if total is None:
        return None, None
    count = _positive_int(parser, args.files_count, "--files-count") or 1
    each = Decimal(str(total)) / count
    return [each] * count, [f"file {i + 1}" for i in range(count)]


def token_input(parser, args, chunks_per_doc=None):
    """(tokens, requests) or None when no embedding input was given."""
    chunks_per_doc = args.chunks_per_doc if chunks_per_doc is None else chunks_per_doc
    _positive_int(parser, chunks_per_doc, "--chunks-per-doc")
    given = [name for name, value in (("--tokens", args.tokens), ("--docs", args.docs), ("--words", args.words))
             if value is not None]
    if len(given) > 1:
        parser.error("use one of --tokens, --docs or --words")
    if args.tokens is not None:
        _positive_int(parser, args.tokens, "--tokens")
        tokens, default_requests = args.tokens, 1
    elif args.docs is not None:
        _positive_int(parser, args.docs, "--docs")
        _positive_int(parser, args.tokens_per_doc, "--tokens-per-doc")
        if args.tokens_per_doc is None:
            parser.error("--docs needs --tokens-per-doc")
        chunks = args.docs * chunks_per_doc
        tokens, default_requests = chunks * args.tokens_per_doc, chunks
    elif args.words is not None:
        _positive_int(parser, args.words, "--words")
        ratio = _positive(parser, args.tokens_per_word, "--tokens-per-word")
        tokens, default_requests = words_to_tokens(args.words, Decimal(str(ratio))), 1
    else:
        return None
    requests = _positive_int(parser, args.requests, "--requests") or default_requests
    return tokens, requests


def chat_input(parser, args):
    if args.chat_tokens is None:
        return None
    _positive_int(parser, args.chat_tokens, "--chat-tokens")
    _positive_int(parser, args.chat_output_tokens, "--chat-output-tokens", allow_zero=True)
    return args.chat_tokens, args.chat_output_tokens


# --------------------------------------------------------------------- output

def plain(number):
    """A Decimal as a short plain string."""
    integral = number == number.to_integral_value()
    rounded = number.quantize(Decimal(1), rounding=ROUND_HALF_EVEN) if integral else number
    text = format(rounded, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_table(headers, rows, right_from=1):
    """Plain text table; columns from `right_from` on are right-aligned."""
    cells = [[str(c) for c in row] for row in [headers] + list(rows)]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    left = len(headers) - right_from

    def line(row):
        return "  ".join(c.rjust(w) if i >= left else c.ljust(w)
                         for i, (c, w) in enumerate(zip(row, widths))).rstrip()

    return "\n".join([line(cells[0]), "  ".join("-" * w for w in widths)]
                     + [line(row) for row in cells[1:]])


def block(title, headers, records, cells, empty="(nothing to show)"):
    return {"title": title, "headers": list(headers), "rows": [list(c) for c in cells],
            "records": records, "empty": empty}


def json_default(value):
    if isinstance(value, Decimal):
        return format(value, "f")
    raise TypeError(f"cannot serialise {type(value).__name__}")


def show(args, headline, blocks, rates, extra=None):
    payload = {"estimate": True, "disclaimer": DISCLOSURE, "built_in_rates_date": RATES_DATE,
               "rates_sources": list(rates.sources), "headline": headline, "skipped_models": rates.skipped}
    payload.update(extra or {})
    payload["sections"] = blocks
    if args.json:
        print(json.dumps(payload, indent=2, default=json_default))
        return
    print(f"Estimate: {headline}")
    for section in blocks:
        print()
        print(section["title"])
        print(render_table(section["headers"], section["rows"]) if section["rows"] else section["empty"])
    if rates.skipped:
        print(f"\n({rates.skipped} catalog model(s) skipped: another pricing unit or no price)")
    print()
    print("Estimate. " + "; ".join(rates.sources)
          + ". Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. "
          "Check the live catalog before you rely on a number.")


def filter_model(parser, model_id, table, what):
    if model_id is not None and model_id not in table:
        known = ", ".join(sorted(table)) or "none"
        parser.error(f"--model: '{model_id}' has no {what} price (known: {known})")
    return {k: v for k, v in table.items() if model_id in (None, k)}


def audio_blocks(durations, rates, per_unit=False):
    costs = transcribe_costs(durations, rates.audio)
    cells, records = [], []
    for model_id, (cost, billed) in costs.items():
        price = rates.audio[model_id]
        cells.append([model_id, unit_price("audio", price), len(durations), plain(billed),
                      "$" + money(cost), price["label"]])
        records.append({"kind": "audio", "model": model_id, "requests": len(durations),
                        "billable_seconds": billed, "cost_usd": cost})
    blocks = [block("Transcription", ["Model", "Rate", "Requests", "Billable s", "Cost", "Source"],
                    records, cells)]
    if per_unit:
        cells, records = [], []
        for model_id, price in rates.audio.items():
            minute = price["per_minute"].quantize(CENT, rounding=ROUND_HALF_EVEN)
            hour = (price["per_minute"] * 60).quantize(CENT, rounding=ROUND_HALF_EVEN)
            cells.append([model_id, "$" + money(minute), "$" + money(hour)])
            records.append({"model": model_id, "per_minute_usd": minute, "per_hour_usd": hour})
        blocks.append(block("Price per unit of audio", ["Model", "1 minute", "1 hour"], records, cells))
    return blocks, costs


def embedding_blocks(tokens, requests, rates, title="Embeddings"):
    cells, records = [], []
    for model_id, price in rates.embeddings.items():
        cost = embedding_cost(tokens, price["per_1m_tokens"])
        cells.append([model_id, unit_price("embeddings", price), tokens, requests, "$" + money(cost),
                      price["label"]])
        records.append({"kind": "embeddings", "model": model_id, "tokens": tokens,
                        "requests": requests, "cost_usd": cost})
    return [block(title, ["Model", "Rate", "Tokens", "Requests", "Cost", "Source"], records, cells)], \
        {r["model"]: r["cost_usd"] for r in records}


def chat_blocks(in_tokens, out_tokens, rates, requests=None, title="Chat"):
    cells, records = [], []
    for model_id, price in rates.chat.items():
        cost = chat_cost(in_tokens, out_tokens, price)
        cells.append([model_id, unit_price("chat", price), f"{in_tokens} in / {out_tokens} out"]
                     + ([requests] if requests is not None else []) + ["$" + money(cost), price["label"]])
        record = {"kind": "chat", "model": model_id, "input_tokens": in_tokens,
                  "output_tokens": out_tokens, "cost_usd": cost}
        if requests is not None:
            record["requests"] = requests
        records.append(record)
    headers = ["Model", "Rate", "Tokens"] + (["Requests"] if requests is not None else []) + ["Cost", "Source"]
    return [block(title, headers, records, cells)], {r["model"]: r["cost_usd"] for r in records}


def free_tier_block(embed=None, chat=None):
    """embed: (tokens, requests); chat: (input tokens, output tokens, requests)."""
    jobs = []
    if embed:
        jobs.append(("embeddings", "bge-base-en-v1.5", embed[0], embed[1]))
    if chat:
        jobs.append(("chat", "granite-4.0-h-micro", chat[0] + chat[1], chat[2]))
    if not jobs:
        return [], None
    cells, records = [], []
    for kind, model_id, tokens, requests in jobs:
        days = free_tier_days(model_id, tokens, requests)
        for tier, (quota_tokens, quota_requests) in FREE_TIERS.items():
            cells.append([tier, model_id, tokens, requests,
                          f"{quota_tokens} tokens / {quota_requests} requests", days[tier]])
            records.append({"tier": tier, "model": model_id, "tokens": tokens, "requests": requests,
                            "quota_tokens": quota_tokens, "quota_requests": quota_requests,
                            "days": days[tier]})
    credits, credit_cells = [], []
    for model_id in list(AUDIO_RATES) + list(EMBEDDING_RATES):
        unit, amount = credit_coverage(model_id)
        credits.append({"model": model_id, "credit_usd": TELEGRAM_CREDIT, "unit": unit, "amount": amount})
        credit_cells.append([model_id, "$" + money(TELEGRAM_CREDIT), f"about {plain(amount)} {unit}"])
    return [
        block("Free tier: whole days the job takes inside the daily quota",
              ["Tier", "Model", "Tokens", "Requests", "Daily quota", "Days"], records, cells),
        block("One-time credit for a linked Telegram account, at built-in rates",
              ["Model", "Credit", "Buys about"], credits, credit_cells)], \
        {"free_tier_days": records, "telegram_credit": credits}


def describe_audio(durations, names):
    text = f"{len(durations)} audio request(s), {plain(sum(durations))} s in total"
    return text + (f" ({', '.join(names)})" if names else "")


# ---------------------------------------------------------------------- commands

def built_in_units():
    rows = []
    for model_id, price in AUDIO_RATES.items():
        rows.append([model_id, "$" + money(price), "$" + money(price * 60), "-"])
    for model_id, price in EMBEDDING_RATES.items():
        rows.append([model_id, "-", "-", "$" + money(price)])
    in_price, out_price = CHAT_RATES["granite-4.0-h-micro"]
    rows.append(["granite-4.0-h-micro", "-", "-", f"${money(in_price)} in / ${money(out_price)} out"])
    return rows


def cmd_models(parser, args, rates):
    cells, records = [], []
    for kind in ("audio", "embeddings", "chat"):
        for model_id, price in getattr(rates, kind).items():
            cells.append([kind, model_id, unit_price(kind, price), price["label"]])
            records.append({"kind": kind, "model": model_id, "price": price})
    tiers = [{"tier": tier, "tokens_per_day": qt, "requests_per_day": qr, "models": sorted(FREE_MODELS)}
             for tier, (qt, qr) in FREE_TIERS.items()]
    free_cells = [[t["tier"], t["tokens_per_day"], t["requests_per_day"], ", ".join(t["models"])]
                  for t in tiers]
    unit_records = {row[0]: dict(zip(["minute", "hour", "per_1m_tokens"], row[1:]))
                    for row in built_in_units()}
    blocks = [block("Prices in use", ["Kind", "Model", "Unit price", "Source"], records, cells),
              block("Built-in rates by the unit (as of %s)" % RATES_DATE,
                    ["Model", "1 minute", "1 hour", "1M input tokens"], unit_records, built_in_units()),
              block("Free tier: a request costs its tokens against the quota",
                    ["Tier", "Tokens a day", "Requests a day", "Models"], tiers, free_cells)]
    free_blocks, extra = free_tier_block(embed=(0, 0))
    blocks.append(free_blocks[1])
    extra = {"free_tier_quotas": tiers}
    return "prices the calculator uses", blocks, extra


def cmd_transcribe(parser, args, rates):
    durations, names = audio_durations(parser, args)
    if durations is None:
        parser.error("give --minutes, --hours or --files")
    sub = Rates()
    sub.audio = filter_model(parser, args.model, rates.audio, "audio")
    sub.sources = rates.sources
    blocks, _ = audio_blocks(durations, sub, per_unit=True)
    return describe_audio(durations, names), blocks, None


def cmd_embed(parser, args, rates):
    found = token_input(parser, args)
    if found is None:
        parser.error("give --tokens, --docs with --tokens-per-doc, or --words")
    tokens, requests = found
    sub = Rates()
    sub.embeddings = filter_model(parser, args.model, rates.embeddings, "embedding")
    sub.sources = rates.sources
    note = (f" ({args.words} words x {args.tokens_per_word:g} tokens per word, rounded up)"
            if args.words is not None else "")
    blocks, _ = embedding_blocks(tokens, requests, sub)
    extra = None
    if args.free_tier:
        free_blocks, extra = free_tier_block(embed=(tokens, requests))
        blocks += free_blocks
    return f"{tokens} input tokens in {requests} request(s){note}", blocks, extra


def cmd_rag(parser, args, rates):
    args.hours, args.minutes, args.files = args.audio_hours, None, None
    args.duration, args.avg_seconds = None, None
    durations, _ = audio_durations(parser, args)
    found = token_input(parser, args)
    if found is None:
        parser.error("give --docs with --tokens-per-doc")
    tokens, requests = found
    chat = chat_input(parser, args)
    chat_requests = _positive_int(parser, args.requests, "--requests") or 1

    blocks, audio_costs = audio_blocks(durations, rates)
    blocks[0]["title"] = "Stage 1: transcription"
    costs = {model_id: cost for model_id, (cost, _) in audio_costs.items()}
    cells, records = [], []
    for model_id, price in rates.embeddings.items():
        cost = embedding_cost(tokens, price["per_1m_tokens"])
        cells.append([model_id, unit_price("embeddings", price),
                      f"{tokens} tokens in {requests} request(s)", "$" + money(cost)])
        records.append({"stage": "embeddings", "model": model_id, "tokens": tokens,
                        "requests": requests, "cost_usd": cost})
        costs[model_id] = cost
    blocks.append(block("Stage 2: embeddings", ["Model", "Rate", "Quantity", "Cost"], records, cells))
    if chat:
        chat_parts, chat_costs = chat_blocks(chat[0], chat[1], rates, requests=chat_requests,
                                             title="Stage 3: chat")
        blocks += chat_parts
        costs.update(chat_costs)
    per_stage = {}
    for kind, models in (("audio", rates.audio), ("embeddings", rates.embeddings),
                         ("chat", rates.chat if chat else {})):
        values = [costs[m] for m in models]
        if values:
            per_stage[kind] = {"lowest_usd": min(values), "highest_usd": max(values)}
    low = sum((v["lowest_usd"] for v in per_stage.values()), Decimal(0))
    high = sum((v["highest_usd"] for v in per_stage.values()), Decimal(0))
    blocks.append(block("Whole pipeline: lowest and highest total over the models listed",
                        ["Lowest total", "Highest total"],
                        {"lowest_total_usd": low, "highest_total_usd": high, "per_stage": per_stage},
                        [["$" + money(low), "$" + money(high)]]))
    extra = None
    if args.free_tier:
        free_blocks, extra = free_tier_block(embed=(tokens, requests),
                                             chat=chat + (chat_requests,) if chat else None)
        blocks += free_blocks
    headline = f"{describe_audio(durations, None)} + {tokens} tokens to embed"
    if chat:
        headline += f" + chat {chat[0]} in / {chat[1]} out tokens"
    return headline, blocks, extra


def cmd_compare(parser, args, rates):
    if args.model is not None:
        known = set(rates.audio) | set(rates.embeddings) | set(rates.chat)
        if args.model not in known:
            parser.error(f"--model: '{args.model}' has no price here")
        rates0 = rates
        rates = Rates()
        rates.__dict__.update({kind: {m: p for m, p in getattr(rates0, kind).items() if m == args.model}
                               for kind in KINDS})
        rates.sources, rates.skipped = rates0.sources, rates0.skipped
    durations, names = audio_durations(parser, args)
    tokens_input = token_input(parser, args)
    chat = chat_input(parser, args)
    if durations is None and tokens_input is None and chat is None:
        parser.error("give an audio, an embedding or a chat input (see the argument groups)")
    blocks, notes = [], []
    if durations is not None:
        part, _ = audio_blocks(durations, rates)
        blocks += part
        notes.append(describe_audio(durations, names))
    if tokens_input is not None:
        part, _ = embedding_blocks(*tokens_input, rates)
        blocks += part
        notes.append(f"{tokens_input[0]} input tokens in {tokens_input[1]} request(s)")
    if chat is not None:
        part, _ = chat_blocks(chat[0], chat[1], rates)
        blocks += part
        notes.append(f"chat {chat[0]} in / {chat[1]} out tokens")
    extra = None
    if args.free_tier:
        free_blocks, extra = free_tier_block(
            embed=tokens_input, chat=chat + (_positive_int(parser, args.requests, "--requests") or 1,)
            if chat else None)
        blocks += free_blocks
    return "; ".join(notes), blocks, extra


def build_rates(args):
    rates = Rates.built_in()
    try:
        if args.base_url and args.endpoint:
            raise RatesError("use either --endpoint or --base-url, not both")
        if args.rates:
            rates.load_file(args.rates)
        if args.endpoint or args.base_url:
            rates.fetch(resolve_endpoint(args.endpoint or args.base_url), args.timeout)
    except RatesError as exc:
        fail(str(exc))
    except OSError as exc:
        fail(f"cannot read the rates file: {exc.strerror or exc}")
    return rates.apply_labels()


def fail(message):
    print(f"error: {message}", file=sys.stderr)
    sys.exit(2)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="calculator.py",
        description=f"{DISCLOSURE}\n\nEstimates of transcription, embedding and RAG costs. "
                    f"Built-in rates as of {RATES_DATE}; replace them with your own.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--rates", metavar="FILE", help="JSON file with your own rates")
    common.add_argument("--endpoint", metavar="URL", help="OpenAI-compatible /v1/models URL for live prices")
    common.add_argument("--base-url", metavar="URL", help="API root (https://host[/v1]); /v1/models is added")
    common.add_argument("--timeout", type=float, default=15.0, help="seconds to wait for live prices (default 15)")
    common.add_argument("--json", action="store_true", help="print JSON instead of tables")
    common.add_argument("--free-tier", action="store_true",
                        help="also show whole days the job takes on the free daily quota")

    p = sub.add_parser("models", parents=[common], help="prices in use and the free tier")
    p.set_defaults(run=cmd_models)

    p = sub.add_parser("transcribe", parents=[common], help="cost of transcribing audio")
    add_audio_args(p)
    p.add_argument("--model", help="one audio model id (default: every priced model)")
    p.set_defaults(run=cmd_transcribe)

    p = sub.add_parser("embed", parents=[common], help="cost of embedding text")
    add_token_args(p)
    p.add_argument("--model", help="one embedding model id (default: every priced model)")
    p.set_defaults(run=cmd_embed)

    p = sub.add_parser("rag", parents=[common], help="transcription + embeddings (+ chat) in one table")
    p.add_argument("--audio-hours", type=float, required=True, metavar="H", help="audio length in hours")
    p.add_argument("--files-count", type=int, metavar="N",
                   help="split the audio into N requests (default 1); the minimum applies to each")
    add_token_args(p)
    add_chat_args(p)
    p.set_defaults(run=cmd_rag)

    p = sub.add_parser("compare", parents=[common], help="the same computations with your own or live rates")
    add_audio_args(p)
    add_token_args(p)
    add_chat_args(p)
    p.add_argument("--model", help="show one model id only")
    p.set_defaults(run=cmd_compare)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be a positive number")
    rates = build_rates(args)
    headline, blocks, extra = args.run(parser, args, rates)
    if args.free_tier and not (extra and extra.get("free_tier_days")):
        blocks.append(block("Free tier", [], [], [],
                            empty="the free tier covers no model of this input: use it for embeddings "
                                  "or chat, or see `models` for its quotas"))
    show(args, headline, blocks, rates, extra)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
