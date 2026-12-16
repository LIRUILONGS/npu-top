# npu-top

[简体中文](https://github.com/LIRUILONGS/npu-top/blob/main/README.md) | English

[![ci](https://github.com/LIRUILONGS/npu-top/actions/workflows/ci.yml/badge.svg)](https://github.com/LIRUILONGS/npu-top/actions/workflows/ci.yml)

Tiny, zero-dependency terminal dashboard for **vLLM / Orinfer** and **Ascend NPU**.

`npu-top` is one Python file and has no third-party runtime packages. It reads two
read-only sources: a vLLM or Orinfer Prometheus endpoint and `npu-smi info`. The result is a
single terminal view that shows both serving quality and NPU health.

![npu-top terminal overview](https://raw.githubusercontent.com/LIRUILONGS/npu-top/main/docs/screenshots/overview.png)

*Live sample: DeepSeek V4 Flash on 8 × Ascend 910B2.*

> Status: alpha. The CLI and JSON schema are usable, but may change before 1.0.

## Why another dashboard?

The existing vLLM dashboards are good at serving metrics, but their hardware views
are usually built around NVIDIA (NVML/DCGM). Ascend servers expose a different
interface, so those views are empty or unsupported. This project keeps the useful
parts of those tools and makes Ascend a first-class citizen:

- Automatic engine detection for vLLM and Orinfer.
- Serving throughput, KV cache (vLLM), queue time, TTFT, E2E latency, preemptions and
  speculative-decoding acceptance in one place.
- Orinfer prefix-cache hit rate; metrics Orinfer does not export are shown as unavailable.
- `npu-smi` AICore, HBM, temperature and power for every card, plus an aggregate row.
- TUI, one-shot text, and JSON output in the same command.
- Zero runtime dependencies; no telemetry and no files written.
- The built wheel is about 22 KB; the source is a single `npu_top.py`.

Related projects that inspired the metric layout:

- [`Gamattention/llm-top`](https://github.com/Gamattention/llm-top): a small vLLM TUI.
- [`InfraWhisperer/llmtop`](https://github.com/InfraWhisperer/llmtop): multi-backend
  monitoring with a single binary.
- [`tomaskir/vllm-monitor`](https://github.com/tomaskir/vllm-monitor): detailed vLLM
  queue, preemption and speculative-decoding metrics.

Those tools are excellent choices on NVIDIA hardware. `npu-top` keeps the same
serving-metric discipline and adds the Ascend hardware view.

## Features

- Live terminal UI with `q` to quit.
- Automatically folds the NPU detail when the terminal is short, keeping concurrency,
  queueing and input/output throughput on screen.
- Multiple vLLM / Orinfer endpoints in one screen.
- Auto-discovers local vLLM / Orinfer services, including authenticated `/metrics` endpoints.
- Rolling-window rates (not just cumulative counters): input/output tokens per second,
  requests per second; preemptions are counted per interval.
- Optional input/generation throughput bar charts with peak, average, and independent scales.
- Histogram-based TTFT, E2E, queue, prefill and decode; TPOT and ITL when the engine exports them.
- Optional sparklines and an optional 8-NPU grouped bar chart.
- `--once` for logs, `--json` for scripts and dashboards.
- English/Chinese UI, automatic color detection, `NO_COLOR` support; `--color` forces color for screenshots.
- API keys from environment variables or dotenv files; keys are never printed.

## Install

Requirements: Python 3.9+, Linux for NPU monitoring, and `npu-smi` in `PATH`.

```bash
# From PyPI (the installed command is still npu-top)
pip install vllm-npu-top

# Or install from source
git clone https://github.com/LIRUILONGS/npu-top.git
cd npu-top
python3 -m pip install --user .
# or
pipx install .
```

You can also run it directly without installing:

```bash
python3 npu_top.py --help
```

## Quick start

```bash
# Default: http://127.0.0.1:8000/metrics + npu-smi info (vLLM or Orinfer)
npu-top

# Auto-discover local vLLM / Orinfer services (with auth if configured)
npu-top --auto

# List discovered services and exit
npu-top --discover

# Orinfer on port 8000, with a 32-request concurrency limit
npu-top -e ds41=http://127.0.0.1:8000 --max-seqs 32 --spark --throughput-chart

# A vLLM DeepSeek endpoint on port 8900, with max-num-seqs
npu-top -e deepseek=http://127.0.0.1:8900 --max-seqs 32 --spark --throughput-chart

# One frame for logs (3 seconds for vLLM; 20 seconds automatically for Orinfer)
npu-top --once

# Long prefill or low traffic: use a longer sampling window
npu-top --once --warmup 15

# Orinfer counters jump at request completion; a 30-second rolling window is smoother
npu-top --once --warmup 15 --rate-window 30

# Instant snapshot without the second sample
npu-top --once --no-warmup

# JSON for automation
npu-top --json

# Optional grouped NPU bar chart
npu-top --chart --spark

# Skip NPU collection on a non-Ascend machine
npu-top --no-npu --once
```

### Auto discovery

`npu-top --auto` scans local vLLM / Orinfer serve processes from `/proc`, probes their
`/metrics` endpoints and builds the endpoint list automatically. Set
`"auto_discover": true` in the config to enable it on every start. Explicit
`-e/--endpoint` arguments always take precedence.

If `/metrics` requires authentication, provide a token with `--api-key`,
`NPU_TOP_API_KEY`, or `api_key_env` / `api_key_file` in the config. Without a token,
an authenticated endpoint returns 401 and `--discover` will be empty.

### Common combinations

Options can be freely combined; order does not matter.

```bash
# Chinese UI + sparklines + throughput bars + grouped chart
npu-top --lang zh --spark --throughput-chart --chart

# One frame for logs or screenshots
npu-top --once --lang zh --spark --chart --no-color

# JSON output
npu-top --json --lang zh

# Custom endpoint + concurrency limit + sparklines + throughput bars
npu-top -e deepseek=http://127.0.0.1:8900 --max-seqs 32 --spark --throughput-chart --lang zh
```

`--once` plus `--json` produces JSON (JSON takes precedence). In JSON mode
`--spark` and `--chart` are ignored. Do not pass `--once` or `--json` when you want
the live TUI.

`--throughput-chart` shows the last 30 samples as input/generation throughput
bar charts in the TUI. It needs continuous sampling; `--once` only collects two
samples, so the chart is of limited use. For long-term history, use Prometheus
plus Grafana.

Keys pressed in the TUI: `q` quits; `Ctrl-C` also stops.

`--chart` adds a grouped bar chart for all eight NPUs below the serving metrics:

![npu-top grouped chart](https://raw.githubusercontent.com/LIRUILONGS/npu-top/main/docs/screenshots/chart.png)

`--no-color` is useful for logs, screenshots, and email:

![npu-top monochrome output](https://raw.githubusercontent.com/LIRUILONGS/npu-top/main/docs/screenshots/nocolor.png)

Example output (text values are illustrative; the screenshots above are real
samples):

```text
npu-top 0.3.3  vLLM / Orinfer + Ascend NPU  2026-12-16 11:30:00
────────────────────────────────────────────────────────
deepseek  DeepSeek-V4-Flash  vllm  http://127.0.0.1:8900/metrics
  Concurrency  ████░░░░░░░░░░░░ 7/32   waiting 0   KV cache █░░░░░░░░░░░   7.2%
  Throughput  prompt      0.0 tok/s   generation    191.7 tok/s   requests  0.00/s
  Latency  TTFT   2.04s  TPOT    39ms  E2E  68.44s  queue     0ms
  Spec decode accept  95.7%   preempt 0   success 6.5K   total in 138.62M / out 4.53M

NPU 算力 / 显存 / 温度 / 功耗
  NPU0  910B2  OK     AICore ███░░░░░░░  32%  HBM ███████████░ 93.6% ( 59.9/ 64.0G)   42C 180.0W
  total  avg AICore  32%   HBM  93.6% (479.3/512.0G)   max temp 42C   total power 1440W
```

## vLLM and Orinfer

`npu-top` detects the engine from the Prometheus metric prefix:

- `vllm:*` is parsed as vLLM.
- `orinfer_*` is parsed as Orinfer.

An Orinfer sample:

```text
ds41  deepseek-v4.1  orinfer  http://127.0.0.1:8000/metrics
  Concurrency  ██████░░░░░░░░░░ 11/32   waiting 0   KV cache n/a
  Throughput  prompt      0.0 tok/s   generation      0.0 tok/s   requests  0.00/s
  Latency  TTFT  11.55s  TPOT      n/a  E2E  41.10s  queue   3.64s
  Spec decode accept     n/a   preempt n/a   success 222   total in 3.26M / out 126.2K
  Prefix cache  58.1%
```

Orinfer does not currently export KV-cache usage, preemption count, MTP draft/accept,
TPOT or ITL. Those fields are shown as `n/a` and serialized as `null`; they are never
fabricated as zero. Request rate is derived from the rolling-window delta of
`orinfer_request_latency_seconds_count`, and prefix-cache hit rate from
`orinfer_cached_prompt_tokens_total / orinfer_prompt_tokens_total`. Orinfer has no
separate success counter, so the UI's "success" value is the completed-request count
from the latency histogram. Orinfer token counters advance when requests complete, so
short windows can show zero during long requests; use `--rate-window 15` or `30` for
rolling throughput.

## API keys

For endpoints passed on the command line, use `NPU_TOP_API_KEY`:

```bash
export NPU_TOP_API_KEY='...'
npu-top -e deepseek=http://127.0.0.1:8900
```

In the config file, each endpoint can name its own environment variable with
`api_key_env`; this avoids putting secrets in JSON. A token can also be read from a
0600 file using `api_key_file`; when both are set, `api_key_env` selects the key from
a dotenv-style file:

```json
{
  "api_key_file": "/etc/vllm-metrics.env",
  "api_key_env": "VLLM_API_KEY"
}
```

`--api-key` exists for quick tests, but it can be visible in the process list, so prefer
`api_key_env` / `api_key_file`.

## Configuration

`npu-top` auto-loads `~/.config/npu-top/config.json` (or
`$XDG_CONFIG_HOME/npu-top/config.json`) if it exists. Pass `--config PATH` to use a
different file. Command-line options override config values.

```json
{
  "interval": 1.0,
  "timeout": 3.0,
  "max_seqs": 32,
  "auto_discover": true,
  "api_key_file": "/etc/vllm-metrics.env",
  "api_key_env": "VLLM_API_KEY",
  "endpoints": [
    {
      "name": "deepseek",
      "url": "http://127.0.0.1:8900",
      "api_key_file": "/etc/vllm-metrics.env",
      "api_key_env": "VLLM_API_KEY",
      "max_seqs": 32
    },
    {
      "name": "qwen",
      "url": "http://127.0.0.1:8000/metrics"
    }
  ]
}
```

Notes:

- `url` may be a base URL (`http://host:8000`) or a full metrics URL.
- `--endpoint` replaces the `endpoints` list from the config; it does not append.
- `auto_discover` prefers local auto-discovered services; falls back to `endpoints` when none are found.
- `max_seqs` is only used for the concurrency bar. It does not change vLLM.
- `npu` can be set to `false` to disable hardware collection.
- `npu_smi` can point to a non-standard `npu-smi` binary.
- `api_key_env` / `api_key_file` may be top-level (global) or per endpoint (endpoint wins).

An example is in [`examples/npu-top.json`](https://github.com/LIRUILONGS/npu-top/blob/main/examples/npu-top.json).

## JSON output

```bash
npu-top --json | jq
```

The schema is intentionally flat and stable enough for simple scripts:

```json
{
  "tool": "npu-top",
  "version": "0.3.3",
  "timestamp": "2026-11-19T10:44:25+08:00",
  "services": [
    {
      "name": "deepseek",
      "url": "http://127.0.0.1:8900/metrics",
      "online": true,
      "model": "deepseek-v4-flash",
      "engine": "vllm",
      "running": 7,
      "waiting": 0,
      "kv_cache_usage": 0.072,
      "generation_tokens_per_second": 191.7,
      "ttft_seconds": 2.04,
      "tpot_seconds": 0.039,
      "spec_decode_accept_percent": 95.7,
      "preemptions": 0,
      "prefix_cache_hit_percent": null,
      "unavailable_metrics": []
    }
  ],
  "npus": [
    {
      "id": 0,
      "name": "910B2",
      "health": "OK",
      "aicore_percent": 32,
      "hbm_used_mb": 61300,
      "hbm_total_mb": 65536,
      "hbm_percent": 93.5,
      "temperature_c": 42,
      "power_w": 180.0
    }
  ],
  "npu_error": null
}
```

`kv_cache_usage` is a ratio from 0 to 1. Throughput fields are per second; on a
single `--json` run the default warm-up waits 3 seconds for vLLM and 20 seconds
for Orinfer before the second sample. Use `--warmup 20` for long-prefill workloads.
Rates use a rolling `--rate-window` (10 seconds by default); Orinfer counters jump
at request completion, so 30 or 60 seconds is a smoother choice. Use `--no-warmup`
if you only need gauges and totals. Metrics not
exported by the engine are `null` and are
listed in `unavailable_metrics`; this includes Orinfer's KV cache, preemptions,
speculative-decoding acceptance, TPOT and ITL.

## NPU support

`npu-top` parses the tabular output of `npu-smi info`. The parser is written for the
format used by Ascend 910B2 servers and tolerates missing power/temperature fields.
If your `npu-smi` output uses a different table layout, open an issue with the
output (redact serial numbers and hostnames) or send a pull request with a fixture.

The tool does not need root for normal `npu-smi info` collection. If your system
requires elevated privileges, grant read access to the relevant device files rather
than running the dashboard as root.

## Scope

This project is deliberately small. It does **not** include:

- NVIDIA NVML/DCGM collection (use an NVIDIA-native dashboard there).
- Multi-node aggregation or Kubernetes service discovery.
- A built-in Prometheus server, alerting, or long-term storage.
- Write operations against vLLM / Orinfer or NPU devices.

Those are good separate projects. The goal here is one small, dependable view that
works on an Ascend box.

## Development

```bash
python3 -m py_compile npu_top.py
python3 -m unittest discover -s tests -v
```

The test suite covers vLLM and Orinfer Prometheus parsing, rolling-window rates, `null`
semantics for unavailable metrics, `npu-smi` parsing, config merging, HTTP fetching
and JSON serialization. It uses only the standard library.

See [RELEASING.md](https://github.com/LIRUILONGS/npu-top/blob/main/RELEASING.md) for the PyPI release process.

## License

MIT. See [LICENSE](https://github.com/LIRUILONGS/npu-top/blob/main/LICENSE).
