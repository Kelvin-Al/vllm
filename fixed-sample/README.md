# Fixed-sample regression for [vLLM #68461](https://github.com/vllm-project/vllm/pull/68461#discussion_r4991797486)

The previous measurement command advanced the benchmark seed at every concurrency
level. With the two archived samples, changing the seed changed 959 of 960
ordered input/output token pairs. For each seed, all 960 pairs matched across
the archived encoder and PD calibration runs.

[Raw test output](results.txt) covers the original PR head and the fix. The
same five tests ran on Windows with Python 3.12.16, pytest 9.2.0 and
prometheus-client 0.26.0. These CPU checks exercise the CLI and its plateau
decision with simulated workers. They do not measure GPU throughput, compare
image bytes, or establish cache isolation.

## Reproduce the regression

Run from a checkout of the fixed PR with the two commits available. The
commands below use POSIX paths. On Windows the interpreter is
`.venv\Scripts\python.exe`. The old implementation should fail three tests.

```bash
old=c9e90f051f8c6a63425fcb3afe0f487834de0657
fixed=85241f8385b14a3fc556eaf410c4c3e0ff5627be
test_file=tests/v1/ec_connector/unit/test_epd_sizing.py
py="$PWD/.venv/bin/python"
before=$(mktemp -d)
git archive "$old" pyproject.toml examples/disaggregated/disaggregated_encoder "$test_file" | tar -x -C "$before"
git show "$fixed:$test_file" > "$before/$test_file"
(cd "$before" && "$py" -m pytest -q --noconftest --tb=short "$test_file")
"$py" -m pytest -q --noconftest --tb=short "$test_file"
```

The original command sent seeds `42, 43` for levels `8, 16` and accepted
separate changes to input and output ordering. The fix sends `42, 42` and
rejects either change before writing a rate.

## Check the archived samples

Clone this evidence branch next to the PR checkout. The two archives and
their checksums are documented in the [experiment guide](../README.md).
Extract into a fresh directory.

```bash
git clone --single-branch --branch epd-sizing-67204-artifacts \
  https://github.com/Kelvin-Al/vllm.git ../epd-sizing-artifacts
art=../epd-sizing-artifacts
data=$(mktemp -d)
mkdir "$data/recorded" "$data/replay"
tar -xzf "$art/epd-sizing-783695-results.tar.gz" -C "$data/recorded"
tar -xzf "$art/epd-sizing-67204-reproducer.tar.gz" -C "$data/replay"
runs="$data/recorded/results-783695"
"$py" "$art/fixed-sample/check_sweeps.py" "$runs"
"$py" "$art/check_results.py" --results "$runs" --reproducer "$data/replay"
"$py" "$art/check_sizing.py" --repo .
```

[The fixture](check_sweeps.py) first compares the recorded lengths for seeds
`6720401` and `6720402` in job `783695`. It then supplies archived lengths in
place of the benchmark subprocess and simulates timestamps, counters and queues.
The first level lacks a backlog so the CLI must reach all three levels.
Both `random-mm` and `custom_image` paths run separate sweeps for each seed.
Two negative cases substitute the other seed's lengths or truncate the input
array at the final level. Both must exit with code 2 and leave no rates file.
The custom JSONL records are placeholders for checking trace staging.
No images are loaded. The original GPU runs used fixed offered rates.
