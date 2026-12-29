"""Check E+PD replay using archived lengths and simulated queues."""

import contextlib
import io
import json
import sys
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path("examples/disaggregated/disaggregated_encoder").resolve()))
from epd_capacity import measure  # noqa: E402

root = Path(sys.argv[1])
samples = {}
for seed, runs in (
    (6720401, ("calibrate-encoder-20", "calibrate-pd-16")),
    (6720402, ("calibrate-encoder-25", "calibrate-pd-20")),
):
    for run in runs:
        config = json.loads((root / run / "wave-window.json").read_text())
        assert config["seed"] == seed
        wave = json.loads((root / run / "wave.json").read_text(encoding="utf-8"))
        assert wave["completed"] == 960 and not wave["failed"]
        lengths = {name: wave[name] for name in ("input_lens", "output_lens")}
        assert all(len(seq) == 960 for seq in lengths.values())
        if seed in samples:
            assert samples[seed] == lengths
            print(f"Seed {seed}: all 960 E and PD length pairs match")
        samples[seed] = lengths

a, b = (
    zip(row["input_lens"], row["output_lens"], strict=True) for row in samples.values()
)
different = sum(x != y for x, y in zip(a, b, strict=True))
print(f"Between seeds: {different} of 960 length pairs differ")


def run_sweep(folder, dataset, seed, change=None):
    args = [
        "measure",
        "--stage",
        "encoder",
        "--target-metrics",
        "e",
        "--peer-metrics",
        "pd",
        "--concurrency-levels",
        "8",
        "16",
        "32",
        "--seed",
        str(seed),
        "--output",
        str(folder / "rates.json"),
        "--",
        "--model",
        "fixture",
        "--num-prompts",
        "960",
        "--dataset-name",
        dataset,
    ]
    if dataset == "custom_image":
        source = folder / "requests.jsonl"
        source.write_text(
            "".join(
                json.dumps({"prompt": str(i), "image_files": [f"{i}.jpg"]}) + "\n"
                for i in range(960)
            ),
            encoding="utf-8",
        )
        args.extend(["--dataset-path", str(source), "--ignore-eos"])

    calls = []

    class Benchmark(contextlib.AbstractContextManager):
        returncode = 0

        def __init__(self, cmd):
            def get(flag):
                return cmd[cmd.index(flag) + 1]

            assert cmd[:3] == ["vllm", "bench", "serve"]
            assert cmd.count("--ignore-eos") == 1
            assert f"--dataset-name={dataset}" in cmd
            if dataset == "custom_image":
                assert Path(get("--dataset-path")).read_text() == source.read_text()
            s, level = int(get("--seed")), int(get("--max-concurrency"))
            calls.append((level, s))
            lengths = dict(samples[s])
            if level == 32 and change == "swap":
                lengths = samples[6720402]
            if level == 32 and change == "truncate":
                lengths["input_lens"] = lengths["input_lens"][:-1]
            stats = {
                "completed": 960,
                "failed": 0,
                "start_times": [i * 4 / 959 for i in range(960)],
            }
            Path(get("--result-filename")).write_text(json.dumps(stats | lengths))
            self.polls = iter([None] * 3)

        def poll(self):
            return next(self.polls, 0)

        def __exit__(self, *args):
            pass

    ticks = {name: cycle(range(5)) for name in ("e", "pd")}

    def scrape(name):
        t = next(ticks[name])
        # Force a non-backlogged first level so the CLI must reach the third.
        waiting = int(name == "e" and len(calls) > 1)
        return t, {"length": 240 * t}, waiting

    err = io.StringIO()
    code = 0
    with (
        patch.object(sys, "argv", args),
        patch.object(measure.subprocess, "Popen", Benchmark),
        patch.object(measure, "snapshot", scrape),
        patch.object(measure, "sleep", lambda _: None),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(err),
    ):
        try:
            measure.main()
        except SystemExit as exc:
            code = exc.code
    output = folder / "rates.json"
    assert calls == [(8, seed), (16, seed), (32, seed)]
    if change:
        assert code == 2 and not output.exists()
        assert (
            "differ from" if change == "swap" else "for every replay request"
        ) in err.getvalue()
    else:
        assert code == 0, err.getvalue()
        result = json.loads(output.read_text())
        assert result["seed"] == seed and [
            r["concurrency"] for r in result["probes"]
        ] == [8, 16, 32]
    print(
        f"PASS {dataset} {calls} {change or 'matched'} "
        f"exit={code}, rates_written={output.exists()}"
    )


print("Archived length fixtures and simulated workers only. No live benchmark.")
for dataset in ("random-mm", "custom_image"):
    for seed, change in [
        (6720401, None),
        (6720402, None),
        (6720401, "swap"),
        (6720401, "truncate"),
    ]:
        with TemporaryDirectory() as temp:
            run_sweep(Path(temp), dataset, seed, change)
