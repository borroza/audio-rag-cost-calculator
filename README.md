# Audio and RAG Cost Calculator

Disclosure: Maintained by NexRoute (https://nexroute.run). Every number here can be replaced with your own rates.

A command-line calculator of what transcription, embeddings and a whole RAG pipeline cost on an
OpenAI-compatible API. One file, Python 3.9 or newer, standard library only: nothing to install,
no account, no key. It ships with a small dated price table and accepts your own rates or the live
`/v1/models` catalog of any compatible endpoint.

Every output is an **estimate** and says so, together with the date of the rates it used.

## Install

There is nothing to install. Save `calculator.py` and run it:

```
python calculator.py --help
```

Optional: run the tests with `python -m unittest discover -s tests -v`.

## Prices in use (built-in table, 2026-12-31)

Prices as published at `https://nexroute.run/v1/models` on 2026-12-31. Check the live catalog
before you rely on a number: `python calculator.py models --base-url https://nexroute.run`.

### Transcription (billed per second of audio, 6-second minimum per request)

| Model | Per minute | Per hour |
|---|---|---|
| `whisper-large-v3-turbo` | $0.000079 | $0.00474 |
| `whisper` | $0.00018 | $0.0108 |
| `nova-3` | $0.00172 | $0.1032 |

### Embeddings (per 1M input tokens)

| Model | 1M input tokens |
|---|---|
| `bge-base-en-v1.5` | $0.002 |
| `bge-m3` | $0.004 |

### Chat (per 1M tokens, used by the `rag` command)

| Model | Input | Output |
|---|---|---|
| `granite-4.0-h-micro` | $0.0046365 | $0.0305454 |

## Usage

### Transcribe audio

```
python calculator.py transcribe --hours 1
```
```
Estimate: 1 audio request(s), 3600 s in total (file 1)

Transcription
Model                   Rate                              Requests  Billable s  Cost                      Source
----------------------  --------------------------------  --------  ----------  -----------  -------------------
whisper-large-v3-turbo  $0.0000790000 / min, 6 s minimum  1         3600        $0.00474000  built-in 2026-12-31
whisper                 $0.000180000 / min, 6 s minimum   1         3600        $0.0108000   built-in 2026-12-31
nova-3                  $0.00172000 / min, 6 s minimum    1         3600        $0.103200    built-in 2026-12-31

Price per unit of audio
Model                   1 minute            1 hour
----------------------  -------------  -----------
whisper-large-v3-turbo  $0.0000790000  $0.00474000
whisper                 $0.000180000    $0.0108000
nova-3                  $0.00172000      $0.103200

Estimate. built-in rates as of 2026-12-31. Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. Check the live catalog before you rely on a number.
```

For separate files the 6-second minimum is applied to each request. Durations are given in seconds
(the files themselves are not read): one `--duration` per file, or one value for all of them, or an
average with `--avg-seconds`.

```
python calculator.py transcribe --files lecture.mp3 interview.wav --duration 2850 620 --model nova-3
```
```
Estimate: 2 audio request(s), 3470 s in total (lecture.mp3, interview.wav)

Transcription
Model   Rate                            Requests  Billable s  Cost                          Source
------  ------------------------------  --------  ----------  ---------------  -------------------
nova-3  $0.00172000 / min, 6 s minimum  2         3470        $0.099473333333  built-in 2026-12-31

Price per unit of audio
Model   1 minute        1 hour
------  -----------  ---------
nova-3  $0.00172000  $0.103200

Estimate. built-in rates as of 2026-12-31. Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. Check the live catalog before you rely on a number.
```

`--minutes M` works the same way; `--files-count N` splits a total into N requests so the minimum
is counted for each.

### Embed text

```
python calculator.py embed --tokens 1000000
```
```
Estimate: 1000000 input tokens in 1 request(s)

Embeddings
Model             Rate                           Tokens   Requests  Cost                      Source
----------------  -----------------------------  -------  --------  -----------  -------------------
bge-base-en-v1.5  $0.00200000 / 1M input tokens  1000000  1         $0.00200000  built-in 2026-12-31
bge-m3            $0.00400000 / 1M input tokens  1000000  1         $0.00400000  built-in 2026-12-31

Estimate. built-in rates as of 2026-12-31. Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. Check the live catalog before you rely on a number.
```

```
python calculator.py embed --docs 200 --tokens-per-doc 500
```
```
Estimate: 100000 input tokens in 200 request(s)

Embeddings
Model             Rate                           Tokens  Requests  Cost                       Source
----------------  -----------------------------  ------  --------  ------------  -------------------
bge-base-en-v1.5  $0.00200000 / 1M input tokens  100000  200       $0.000200000  built-in 2026-12-31
bge-m3            $0.00400000 / 1M input tokens  100000  200       $0.000400000  built-in 2026-12-31

Estimate. built-in rates as of 2026-12-31. Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. Check the live catalog before you rely on a number.
```

`--chunks-per-doc C` turns N documents into N x C requests. `--words W` converts words to tokens
with the stated assumption of 1.33 tokens per word (rounded up); change it with `--tokens-per-word`.
`--requests` overrides the number of requests, which matters only for the free tier.

### A whole RAG pipeline

```
python calculator.py rag --audio-hours 5 --docs 100 --tokens-per-doc 800 --chunks-per-doc 4 --chat-tokens 100000 --chat-output-tokens 20000
```
```
Estimate: 1 audio request(s), 18000 s in total + 320000 tokens to embed + chat 100000 in / 20000 out tokens

Stage 1: transcription
Model                   Rate                              Requests  Billable s  Cost                     Source
----------------------  --------------------------------  --------  ----------  ----------  -------------------
whisper-large-v3-turbo  $0.0000790000 / min, 6 s minimum  1         18000       $0.0237000  built-in 2026-12-31
whisper                 $0.000180000 / min, 6 s minimum   1         18000       $0.0540000  built-in 2026-12-31
nova-3                  $0.00172000 / min, 6 s minimum    1         18000       $0.516000   built-in 2026-12-31

Stage 2: embeddings
Model             Rate                           Quantity                                 Cost
----------------  -----------------------------  -------------------------------  ------------
bge-base-en-v1.5  $0.00200000 / 1M input tokens  320000 tokens in 400 request(s)  $0.000640000
bge-m3            $0.00400000 / 1M input tokens  320000 tokens in 400 request(s)   $0.00128000

Stage 3: chat
Model                Rate                                    Tokens                 Requests  Cost                       Source
-------------------  --------------------------------------  ---------------------  --------  ------------  -------------------
granite-4.0-h-micro  $0.00463650 in / $0.0305454 out per 1M  100000 in / 20000 out  1         $0.001074558  built-in 2026-12-31

Whole pipeline: lowest and highest total over the models listed
Lowest total  Highest total
------------  -------------
$0.025414558   $0.518354558

Estimate. built-in rates as of 2026-12-31. Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. Check the live catalog before you rely on a number.
```

The chat stage is optional (`--chat-tokens IN`, `--chat-output-tokens OUT`); without it the table
has two stages.

### Free tier

The permanent free tier covers the chat model `granite-4.0-h-micro` and the embedding model
`bge-base-en-v1.5`: 10,000 tokens and 20 requests a day after an e-mail sign-up (no phone, no KYC,
no card), or 30,000 tokens and 60 requests a day with a linked Telegram account. Linking Telegram
also brings a one-time $0.30 credit. Top-up starts from $2 in USDT.

Add `--free-tier` to see how many whole days a job takes inside that daily quota:

```
python calculator.py embed --tokens 1000000 --free-tier
```
```
Estimate: 1000000 input tokens in 1 request(s)

Embeddings
Model             Rate                           Tokens   Requests  Cost                      Source
----------------  -----------------------------  -------  --------  -----------  -------------------
bge-base-en-v1.5  $0.00200000 / 1M input tokens  1000000  1         $0.00200000  built-in 2026-12-31
bge-m3            $0.00400000 / 1M input tokens  1000000  1         $0.00400000  built-in 2026-12-31

Free tier: whole days the job takes inside the daily quota
Tier      Model             Tokens   Requests  Daily quota                 Days
--------  ----------------  -------  --------  --------------------------  ----
base      bge-base-en-v1.5  1000000  1         10000 tokens / 20 requests   100
telegram  bge-base-en-v1.5  1000000  1         30000 tokens / 60 requests    34

One-time credit for a linked Telegram account, at built-in rates
Model                   Credit                 Buys about
----------------------  ---------  ----------------------
whisper-large-v3-turbo  $0.300000       about 63.29 hours
whisper                 $0.300000       about 27.78 hours
nova-3                  $0.300000        about 2.91 hours
bge-base-en-v1.5        $0.300000  about 150000000 tokens
bge-m3                  $0.300000   about 75000000 tokens

Estimate. built-in rates as of 2026-12-31. Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. Check the live catalog before you rely on a number.
```

The arithmetic behind those lines:

- 1,000,000 tokens / 10,000 tokens a day = **100 days** on the base quota; 1,000,000 / 30,000 = 33.3,
  so **34 whole days** on the Telegram quota.
- A day is finished only when both limits allow it: 320,000 tokens in 400 requests take
  max(32, 20) = 32 days on the base quota and max(11, 7) = 11 days with Telegram.
- $0.30 / $0.00474 an hour = **63.29 hours** of `whisper-large-v3-turbo`; $0.30 / $0.002 per 1M =
  **150,000,000 tokens** of `bge-base-en-v1.5`.
- For chat, input and output tokens both count against the token quota.

### Bring your own rates

`compare` runs the same computations with your rates. A rates file is JSON; every section is
optional, a model id in it overrides the built-in price of the same id, and the built-in models stay
listed next to yours so the "your own rates" column is always there:

```json
{
  "audio": {"my-model": {"per_minute": 0.002, "minimum_seconds": 6}},
  "embeddings": {"my-embed": {"per_1m_tokens": 0.02}, "bge-m3": {"per_1m_tokens": 0.0035}},
  "chat": {"my-chat": {"input_per_1m_tokens": 0.10, "output_per_1m_tokens": 0.20}}
}
```

Save it as `my_rates.json` and combine any inputs:

```
python calculator.py compare --rates my_rates.json --hours 1 --tokens 500000
```
```
Estimate: 1 audio request(s), 3600 s in total (file 1); 500000 input tokens in 1 request(s)

Transcription
Model                   Rate                              Requests  Billable s  Cost                      Source
----------------------  --------------------------------  --------  ----------  -----------  -------------------
whisper-large-v3-turbo  $0.0000790000 / min, 6 s minimum  1         3600        $0.00474000  built-in 2026-12-31
whisper                 $0.000180000 / min, 6 s minimum   1         3600        $0.0108000   built-in 2026-12-31
nova-3                  $0.00172000 / min, 6 s minimum    1         3600        $0.103200    built-in 2026-12-31
my-model                $0.00200000 / min, 6 s minimum    1         3600        $0.120000                   file

Embeddings
Model             Rate                           Tokens  Requests  Cost                      Source
----------------  -----------------------------  ------  --------  -----------  -------------------
bge-base-en-v1.5  $0.00200000 / 1M input tokens  500000  1         $0.00100000  built-in 2026-12-31
bge-m3            $0.00350000 / 1M input tokens  500000  1         $0.00175000                 file
my-embed          $0.0200000 / 1M input tokens   500000  1         $0.0100000                  file

Estimate. built-in rates as of 2026-12-31; file my_rates.json. Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. Check the live catalog before you rely on a number.
```

`--rates` and `--endpoint` work on every command, not only on `compare`.

### Fetch live prices from an endpoint

`--endpoint URL` takes an OpenAI-compatible `/v1/models` JSON; `--base-url URL` takes the API root
and adds `/v1/models` itself. No key is sent, the catalog is public on such endpoints. The pricing
shapes it reads are `{"unit": "per_minute", "per_minute_usd": ..., "minimum_seconds": ...}`,
`{"unit": "per_1m_tokens", "input_per_1m_usd": ..., "output_per_1m_usd": ...}` and
`{"unit": "per_image", "per_image_usd": ...}`; models priced another way are counted as skipped.

```
python calculator.py embed --base-url https://nexroute.run --tokens 1000000 --model bge-base-en-v1.5
```
```
Estimate: 1000000 input tokens in 1 request(s)

Embeddings
Model             Rate                           Tokens   Requests  Cost                                     Source
----------------  -----------------------------  -------  --------  -----------  ----------------------------------
bge-base-en-v1.5  $0.00200000 / 1M input tokens  1000000  1         $0.00200000  live, fetched 2026-12-31 08:56 UTC

(2 catalog model(s) skipped: another pricing unit or no price)

Estimate. built-in rates as of 2026-12-31; live prices fetched 2026-12-31T08:56:48Z. Amounts in USD to 12 decimal places (half-even), nothing rounded in your favour. Check the live catalog before you rely on a number.
```

Offline, behind a DNS error or with a non-JSON answer the command stops with a clear message and
exit code 2 instead of guessing: `error: cannot fetch live prices: ...`.

### JSON output

Every command takes `--json` and prints one object: `estimate: true`, the disclosure, the date of the
built-in rates, the rates sources, and for each table its headers, rows and the same numbers as
exact decimal strings (`cost_usd`).

```
python calculator.py transcribe --hours 1 --json
```

## Limitations

- Every figure is an estimate. Audio is billed per second with a 6-second minimum per request; real
  invoices depend on how your files are split into requests.
- Token counts depend on language, script and tokenizer. The words-to-tokens ratio (1.33) is an
  assumption for English text; count real tokens for anything that matters.
- The built-in table is a snapshot dated 2026-12-31; `--endpoint` gives you the catalog as it is now.
- Prices of other providers are not quoted here: they are not verified by this project.
- Image and per-character pricing are recognized in a catalog but not computed.

## License

MIT, see `LICENSE`.
