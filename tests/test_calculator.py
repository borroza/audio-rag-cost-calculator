"""Unit tests for calculator.py: python -m unittest discover -s tests -v"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from decimal import Decimal
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import calculator as calc  # noqa: E402

D = Decimal


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        calc.main(list(argv))
    return out.getvalue()


def run_json(*argv):
    return json.loads(run_cli(*argv, "--json"))


def section(payload, title_start):
    found = [s for s in payload["sections"] if s["title"].startswith(title_start)]
    assert len(found) == 1, [s["title"] for s in payload["sections"]]
    return found[0]


class MinimumSecondsTests(unittest.TestCase):
    def test_short_files_are_billed_as_six_seconds(self):
        self.assertEqual(calc.billable_seconds(D("3.2"), 6), 6)
        self.assertEqual(calc.billable_seconds(D("0.4"), 6), 6)
        self.assertEqual(calc.billable_seconds(D("6"), 6), 6)

    def test_fractional_seconds_round_up_to_whole_seconds(self):
        self.assertEqual(calc.billable_seconds(D("6.5"), 6), 7)
        self.assertEqual(calc.billable_seconds(D("3599.01"), 6), 3600)

    def test_minimum_applies_per_request(self):
        one, many = [D("12")], [D("3")] * 4
        rates = calc.Rates.built_in().audio
        self.assertEqual(calc.transcribe_costs(one, rates)["whisper"][0], D("0.000036"))
        self.assertEqual(calc.transcribe_costs(many, rates)["whisper"][0], D("0.000072"))

    def test_minimum_from_live_catalog(self):
        rates = calc.Rates()
        rates.parse_catalog({"data": [{"id": "a", "pricing": {"unit": "per_minute",
                                                              "per_minute_usd": 0.1, "minimum_seconds": 10}}]}, "fixture")
        self.assertEqual(calc.transcribe_costs([D("4")], rates.audio)["a"][0], D("0.016666666667"))


class ConversionsTests(unittest.TestCase):
    def test_one_hour_per_model(self):
        per_hour = run_json("transcribe", "--hours", "1")
        costs = {r["model"]: D(r["cost_usd"]) for r in section(per_hour, "Transcription")["records"]}
        self.assertEqual(costs["whisper-large-v3-turbo"], D("0.004740000000"))
        self.assertEqual(costs["whisper"], D("0.010800000000"))
        self.assertEqual(costs["nova-3"], D("0.103200000000"))

    def test_minutes_and_hours_agree(self):
        by_minutes = section(run_json("transcribe", "--minutes", "90"), "Transcription")["records"]
        by_hours = section(run_json("transcribe", "--hours", "1.5"), "Transcription")["records"]
        self.assertEqual(by_minutes, by_hours)
        self.assertEqual(D(by_minutes[0]["cost_usd"]), D("0.007110000000"))

    def test_per_minute_is_one_sixtieth_of_an_hour(self):
        units = section(run_json("transcribe", "--minutes", "1"), "Price per unit")["records"]
        for record in units:
            self.assertEqual(D(record["per_hour_usd"]), D(record["per_minute_usd"]) * 60)

    def test_files_with_duration_and_average(self):
        per_file = section(run_json("transcribe", "--files", "a.mp3", "b.wav", "c.ogg",
                                    "--duration", "10", "20", "5"), "Transcription")["records"][0]
        self.assertEqual((D(per_file["billable_seconds"]), D(per_file["cost_usd"])), (D("36"), D("0.000047400000")))
        average = section(run_json("transcribe", "--files", "a.mp3", "b.wav", "--avg-seconds", "10"),
                          "Transcription")["records"][0]
        self.assertEqual((D(average["billable_seconds"]), D(average["cost_usd"])), (D("20"), D("0.000026333333")))

    def test_files_count_splits_total(self):
        split = section(run_json("transcribe", "--minutes", "1", "--files-count", "10"),
                        "Transcription")["records"][0]
        whole = section(run_json("transcribe", "--minutes", "1"), "Transcription")["records"][0]
        self.assertEqual(split["requests"], 10)
        self.assertEqual(D(split["cost_usd"]), D(whole["cost_usd"]))

    def test_unknown_model_is_a_usage_error(self):
        with self.assertRaises(SystemExit) as caught:
            run_cli("transcribe", "--hours", "1", "--model", "no-such-model")
        self.assertEqual(caught.exception.code, 2)


class EmbeddingsTests(unittest.TestCase):
    def test_one_million_tokens_costs_the_rate(self):
        records = section(run_json("embed", "--tokens", "1000000"), "Embeddings")["records"]
        self.assertEqual({r["model"]: D(r["cost_usd"]) for r in records},
                         {"bge-base-en-v1.5": D("0.002000000000"), "bge-m3": D("0.004000000000")})

    def test_docs_times_tokens_per_doc(self):
        tokens = calc.embedding_cost(200 * 500, D("0.002"))
        self.assertEqual(tokens, D("0.000200000000"))
        records = section(run_json("embed", "--docs", "200", "--tokens-per-doc", "500"), "Embeddings")["records"]
        self.assertEqual((records[0]["tokens"], records[0]["requests"]), (100000, 200))

    def test_chunks_per_doc_multiplies_tokens_and_requests(self):
        records = section(run_json("embed", "--docs", "10", "--tokens-per-doc", "1000",
                                   "--chunks-per-doc", "4"), "Embeddings")["records"][0]
        self.assertEqual((records["tokens"], records["requests"]), (40000, 40))

    def test_words_to_tokens(self):
        self.assertEqual(calc.words_to_tokens(10000), 13300)
        self.assertEqual(calc.words_to_tokens(10, D("1.5")), 15)
        self.assertEqual(calc.words_to_tokens(1), 2)  # 1.33 rounds up
        records = section(run_json("embed", "--words", "10000", "--tokens-per-word", "1.5"),
                          "Embeddings")["records"][0]
        self.assertEqual(records["tokens"], 15000)

    def test_chat_cost(self):
        price = calc.Rates.built_in().chat["granite-4.0-h-micro"]
        self.assertEqual(calc.chat_cost(1_000_000, 0, price), D("0.004636500000"))
        self.assertEqual(calc.chat_cost(0, 1_000_000, price), D("0.030545400000"))
        self.assertEqual(calc.chat_cost(100000, 20000, price), D("0.001074558000"))


class RagPipelineTests(unittest.TestCase):
    def test_totals_are_the_sum_of_stages(self):
        payload = run_json("rag", "--audio-hours", "5", "--docs", "100", "--tokens-per-doc", "800",
                           "--chunks-per-doc", "4", "--chat-tokens", "100000", "--chat-output-tokens", "20000")
        audio = {r["model"]: D(r["cost_usd"]) for r in section(payload, "Stage 1")["records"]}
        embed = {r["model"]: D(r["cost_usd"]) for r in section(payload, "Stage 2")["records"]}
        chat = {r["model"]: D(r["cost_usd"]) for r in section(payload, "Stage 3")["records"]}
        self.assertEqual(audio["whisper-large-v3-turbo"], D("0.023700000000"))
        self.assertEqual(embed["bge-m3"], D("0.001280000000"))
        self.assertEqual(chat["granite-4.0-h-micro"], D("0.001074558000"))
        total = section(payload, "Whole pipeline")["records"]
        self.assertEqual(D(total["lowest_total_usd"]),
                         min(audio.values()) + min(embed.values()) + min(chat.values()))
        self.assertEqual(D(total["highest_total_usd"]),
                         max(audio.values()) + max(embed.values()) + max(chat.values()))
        self.assertEqual(D(total["lowest_total_usd"]), D("0.025414558000"))

    def test_pipeline_without_chat(self):
        payload = run_json("rag", "--audio-hours", "1", "--docs", "10", "--tokens-per-doc", "100")
        self.assertEqual([s["title"] for s in payload["sections"]],
                         ["Stage 1: transcription", "Stage 2: embeddings", "Whole pipeline: lowest and "
                          "highest total over the models listed"])
        total = section(payload, "Whole pipeline")["records"]
        self.assertEqual(D(total["lowest_total_usd"]), D("0.004742000000"))

    def test_split_audio_applies_minimum_per_request(self):
        payload = run_json("rag", "--audio-hours", "1", "--files-count", "600", "--docs", "1",
                           "--tokens-per-doc", "100")
        self.assertEqual(D(section(payload, "Stage 1")["records"][0]["billable_seconds"]), 3600)
        tiny = run_json("rag", "--audio-hours", "0.5", "--files-count", "600", "--docs", "1",
                        "--tokens-per-doc", "100")
        self.assertEqual(D(section(tiny, "Stage 1")["records"][0]["billable_seconds"]), 3600)


class RatesFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, text):
        path = os.path.join(self.tmp.name, "rates.json")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        return path

    def test_sections_and_override(self):
        rates = calc.Rates.built_in().apply_labels()
        rates.load_file(self.write(json.dumps({
            "audio": {"mine": {"per_minute": 0.002, "minimum_seconds": 10}},
            "embeddings": {"mine-e": {"per_1m_tokens": 0.02}, "bge-m3": {"per_1m_tokens": 0.0035}},
            "chat": {"mine-c": {"input_per_1m_tokens": 0.1, "output_per_1m_tokens": 0.2}}}))).apply_labels()
        self.assertEqual(rates.audio["mine"], {"per_minute": D("0.002"), "minimum_seconds": D("10"),
                                               "source": rates.sources[1], "label": "file"})
        self.assertEqual(rates.embeddings["bge-m3"]["per_1m_tokens"], D("0.0035"))
        self.assertEqual(rates.chat["mine-c"]["output_per_1m"], D("0.2"))
        self.assertEqual(len(rates.audio), 4)

    def test_live_shape_keys_are_accepted_in_a_file(self):
        rates = calc.Rates()
        rates.load_file(self.write(json.dumps({
            "embeddings": {"e": {"input_per_1m_usd": 0.01}},
            "chat": {"c": {"input_per_1m_usd": 0.1, "output_per_1m_usd": 0.2}},
            "audio": {"a": {"per_minute_usd": 0.001}}})))
        self.assertEqual(rates.embeddings["e"]["per_1m_tokens"], D("0.01"))
        self.assertEqual(rates.chat["c"]["input_per_1m"], D("0.1"))
        self.assertEqual(rates.audio["a"]["per_minute"], D("0.001"))

    def test_compare_uses_file_rates(self):
        path = self.write(json.dumps({"audio": {"mine": {"per_minute": 0.002}},
                                      "embeddings": {"mine-e": {"per_1m_tokens": 0.02}}}))
        payload = run_json("compare", "--rates", path, "--minutes", "30", "--tokens", "500000")
        audio = {r["model"]: D(r["cost_usd"]) for r in section(payload, "Transcription")["records"]}
        embed = {r["model"]: D(r["cost_usd"]) for r in section(payload, "Embeddings")["records"]}
        self.assertEqual(audio["mine"], D("0.060000000000"))
        self.assertEqual(embed["mine-e"], D("0.010000000000"))
        self.assertIn("whisper", audio)
        self.assertTrue(payload["estimate"])
        self.assertEqual(payload["built_in_rates_date"], calc.RATES_DATE)

    def test_bad_files_are_rejected(self):
        bad = [json.dumps({"audiox": {}}), json.dumps({"audio": {"m": {}}}),
               json.dumps({"audio": {"m": {"per_minute": -1}}}),
               json.dumps({"audio": {"m": {"per_minute": "abc"}}}),
               json.dumps({"embeddings": {"m": {"per_1m_tokens": True}}}), "{not json"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(calc.RatesError):
                calc.Rates().load_file(self.write(text))

    def test_compare_without_input_is_a_usage_error(self):
        with self.assertRaises(SystemExit):
            run_cli("compare", "--rates", self.write("{}"))


LIVE_CATALOG = json.dumps({"object": "list", "data": [
    {"id": "audio-fast", "type": "audio", "pricing": {"currency": "USD", "unit": "per_minute",
                                                        "per_minute_usd": 0.0001, "minimum_seconds": 6.0}},
    {"id": "audio-other", "pricing": {"unit": "per_minute", "per_minute_usd": 0.5, "minimum_seconds": 15}},
    {"id": "emb-small", "type": "embedding", "pricing": {"unit": "per_1m_tokens", "input_per_1m_usd": 0.01}},
    {"id": "chat-x", "type": "chat", "pricing": {"unit": "per_1m_tokens", "input_per_1m_usd": 0.1,
                                                   "output_per_1m_usd": 0.2}},
    {"id": "pic", "type": "image", "pricing": {"unit": "per_image", "per_image_usd": 0.04}},
    {"id": "chars", "type": "text", "pricing": {"unit": "per_1k_chars", "per_1k_chars_usd": 0.001}},
    {"id": "unpriced", "type": "chat"},
    {"id": "broken", "pricing": {"unit": "per_minute", "per_minute_usd": "many"}},
    {"pricing": {"unit": "per_minute", "per_minute_usd": 0.1}},
]})


class LivePricesTests(unittest.TestCase):
    def setUp(self):
        self.rates = calc.Rates()
        self.rates.parse_catalog(json.loads(LIVE_CATALOG), "test fixture").apply_labels()

    def test_audio_embeddings_chat_and_images_are_parsed(self):
        self.assertEqual(self.rates.audio["audio-fast"],
                         {"per_minute": D("0.0001"), "minimum_seconds": D("6"), "source": "test fixture",
                          "label": "live"})
        self.assertEqual(self.rates.audio["audio-other"]["minimum_seconds"], D("15"))
        self.assertEqual(self.rates.embeddings["emb-small"]["per_1m_tokens"], D("0.01"))
        self.assertEqual(self.rates.chat["chat-x"], {"input_per_1m": D("0.1"), "output_per_1m": D("0.2"),
                                                     "source": "test fixture", "label": "live"})
        self.assertEqual(self.rates.images["pic"]["per_image"], D("0.04"))

    def test_other_units_and_broken_entries_are_skipped(self):
        self.assertEqual(self.rates.skipped, 4)
        self.assertNotIn("chars", self.rates.chat)

    def test_a_bare_list_is_accepted_and_a_bad_shape_refused(self):
        rates = calc.Rates()
        rates.parse_catalog(json.loads(LIVE_CATALOG)["data"], "list")
        self.assertIn("audio-fast", rates.audio)
        with self.assertRaises(calc.RatesError):
            calc.Rates().parse_catalog({"data": {"id": "x"}}, "bad")
        with self.assertRaises(calc.RatesError):
            calc.Rates().parse_catalog("text", "bad")

    def test_fetched_prices_drive_the_computation(self):
        with mock.patch.object(calc.urllib.request, "urlopen",
                               return_value=io.BytesIO(LIVE_CATALOG.encode("utf-8"))):
            payload = run_json("compare", "--endpoint", "https://example.invalid/v1/models", "--minutes", "1",
                               "--tokens", "1000000", "--chat-tokens", "1000000")
        audio = {r["model"]: D(r["cost_usd"]) for r in section(payload, "Transcription")["records"]}
        self.assertEqual(audio["audio-fast"], D("0.000100000000"))
        self.assertEqual(audio["whisper"], D("0.000180000000"))  # built-in models stay listed
        self.assertEqual({r["model"]: D(r["cost_usd"]) for r in section(payload, "Chat")["records"]}["chat-x"],
                         D("0.100000000000"))
        self.assertEqual(payload["skipped_models"], 4)
        self.assertTrue(payload["rates_sources"][1].startswith("live prices fetched "))

    def test_offline_is_a_clean_error(self):
        error = urllib.error.URLError("no network")
        with mock.patch.object(calc.urllib.request, "urlopen", side_effect=error), \
                contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
            calc.main(["compare", "--endpoint", "https://example.invalid/v1/models", "--minutes", "1"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("cannot fetch live prices: no network", err.getvalue())

    def test_bad_json_and_http_status(self):
        with mock.patch.object(calc.urllib.request, "urlopen", return_value=io.BytesIO(b"<html>")),                 self.assertRaises(calc.RatesError) as caught:
            calc.Rates().fetch("https://example.invalid/v1/models", 5)
        self.assertIn("not JSON", str(caught.exception))
        status = urllib.error.HTTPError("https://example.invalid", 404, "Not Found", {}, None)
        with mock.patch.object(calc.urllib.request, "urlopen", side_effect=status),                 self.assertRaises(calc.RatesError) as caught:
            calc.Rates().fetch("https://example.invalid/v1/models", 5)
        self.assertIn("HTTP 404", str(caught.exception))

    def test_endpoint_url_forms(self):
        for given, expected in (("https://h.example", "https://h.example/v1/models"),
                                ("https://h.example/", "https://h.example/v1/models"),
                                ("https://h.example/v1", "https://h.example/v1/models"),
                                ("https://h.example/api/v1/models", "https://h.example/api/v1/models"),
                                ("http://127.0.0.1:8000", "http://127.0.0.1:8000/v1/models")):
            with self.subTest(given):
                self.assertEqual(calc.resolve_endpoint(given), expected)
        for bad in ("h.example/v1/models", "ftp://h.example/v1/models"):
            with self.subTest(bad), self.assertRaises(calc.RatesError):
                calc.resolve_endpoint(bad)


class FreeTierTests(unittest.TestCase):
    def test_days_needed(self):
        self.assertEqual(calc.days_needed(0, 0, 10_000, 20), 0)
        self.assertEqual(calc.days_needed(10_000, 20, 10_000, 20), 1)
        self.assertEqual(calc.days_needed(10_001, 1, 10_000, 20), 2)
        self.assertEqual(calc.days_needed(100, 21, 10_000, 20), 2)
        self.assertEqual(calc.days_needed(1_000_000, 1, 10_000, 20), 100)

    def test_one_million_tokens_on_the_free_tier(self):
        days = calc.free_tier_days("bge-base-en-v1.5", 1_000_000, 1)
        self.assertEqual(days, {"base": 100, "telegram": 34})
        self.assertIsNone(calc.free_tier_days("bge-m3", 1_000_000, 1))
        self.assertIsNone(calc.free_tier_days("whisper", 1_000_000, 1))

    def test_cli_flag_reports_days_per_tier(self):
        payload = run_json("embed", "--docs", "100", "--tokens-per-doc", "800", "--chunks-per-doc", "4",
                           "--free-tier")
        rows = {(r["tier"], r["model"]): r["days"] for r in payload["free_tier_days"]}
        self.assertEqual(rows, {("base", "bge-base-en-v1.5"): 32, ("telegram", "bge-base-en-v1.5"): 11})
        self.assertTrue(section(payload, "Free tier")["rows"])
        text = run_cli("embed", "--tokens", "1000000", "--free-tier")
        self.assertIn("Estimate", text)
        self.assertIn(calc.RATES_DATE, text)

    def test_chat_counts_input_plus_output_tokens(self):
        payload = run_json("rag", "--audio-hours", "1", "--docs", "1", "--tokens-per-doc", "100",
                           "--chat-tokens", "9000", "--chat-output-tokens", "2000", "--requests", "3",
                           "--free-tier")
        rows = {(r["tier"], r["model"]): r["days"] for r in payload["free_tier_days"]}
        self.assertEqual(rows[("base", "granite-4.0-h-micro")], 2)
        self.assertEqual(rows[("telegram", "granite-4.0-h-micro")], 1)
        self.assertEqual(rows[("base", "bge-base-en-v1.5")], 1)

    def test_telegram_credit_coverage(self):
        self.assertEqual(calc.credit_coverage("whisper-large-v3-turbo"), ("hours", D("63.29")))
        self.assertEqual(calc.credit_coverage("bge-base-en-v1.5"), ("tokens", D("150000000")))
        self.assertEqual(calc.credit_coverage("bge-m3"), ("tokens", D("75000000")))
        self.assertIsNone(calc.credit_coverage("unknown"))


class OutputTests(unittest.TestCase):
    def test_money_keeps_six_significant_digits(self):
        self.assertEqual(calc.money(D("0.3")), "0.300000")
        self.assertEqual(calc.money(D("0.000079")), "0.0000790000")
        self.assertEqual(calc.money(D("0.00474")), "0.00474000")
        self.assertEqual(calc.money(D("0")), "0.000000")
        self.assertEqual(calc.money(D("1.5")), "1.500000")
        self.assertEqual(calc.money(D("0.0000000000001")), "0.000000")

    def test_disclosure_and_rates_date_always_printed(self):
        for argv in (("models",), ("transcribe", "--hours", "1"), ("embed", "--tokens", "1000"),
                     ("rag", "--audio-hours", "1", "--docs", "2", "--tokens-per-doc", "10")):
            with self.subTest(argv):
                text = run_cli(*argv)
                self.assertTrue(text.startswith("Estimate: "), text[:40])
                self.assertIn(calc.RATES_DATE, text)
                self.assertIn("nothing rounded in your favour", text)
                payload = run_json(*argv, "--json")
                self.assertEqual(payload["disclaimer"], calc.DISCLOSURE)
                self.assertTrue(payload["estimate"])


if __name__ == "__main__":
    unittest.main()
