#!/usr/bin/env python3
"""npu-top: a tiny zero-dependency terminal dashboard for vLLM/Orinfer + Ascend NPU.

The tool reads two read-only sources:
  * a vLLM or Orinfer Prometheus endpoint (default: http://127.0.0.1:8000/metrics)
  * ``npu-smi info`` for Ascend hardware counters

It intentionally has no third-party dependencies and does not write any state.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import select
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

__version__ = "0.3.3"
DEFAULT_ENDPOINT = "http://127.0.0.1:8000"
MAX_METRICS_BYTES = 16 * 1024 * 1024

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"

SPARK = "▁▂▃▄▅▆▇█"


STRINGS = {
    "en": {
        "subtitle": "vLLM / Orinfer + Ascend NPU",
        "concurrency": "Active",
        "waiting": "sched wait",
        "waiting_hint": "wait≠queue full",
        "wait_reason": "(capacity {capacity} / deferred {deferred})",
        "swap": "swap",
        "kv": "KV cache",
        "prefix_cache": "Prefix cache",
        "throughput": "Throughput",
        "prompt": "prompt",
        "generation": "generation",
        "requests": "requests",
        "latency": "Latency",
        "queue": "queue",
        "spec": "Spec decode",
        "accept": "accept",
        "preempt": "preempt",
        "success": "success",
        "total": "total",
        "in": "in",
        "out": "out",
        "trend": "trend",
        "running": "running",
        "throughput_chart_title": "Throughput bar chart",
        "throughput_chart_scale": "last 30 samples · independent scales · tok/s",
        "peak": "peak",
        "avg": "avg",
        "chart_oldest": "oldest",
        "chart_now": "now",
        "npu_title": "NPU compute / HBM / Temp / Power",
        "compact": "compact",
        "aicore": "AICore",
        "aivector": "AIVector",
        "hbm": "HBM",
        "hbm_bw": "BW",
        "temp": "Temp",
        "power": "Power",
        "avg_aicore": "avg AICore",
        "avg_window": "{window:.0f}s avg",
        "instant": "instant",
        "npu_legend": "A=AICore  V=AIVector  BW=HBM bandwidth  ·  per-card instant, total {window:.0f}s avg",
        "max_temp": "max temp",
        "total_power": "total power",
        "offline": "offline",
        "no_npu": "No NPU data",
        "chart_title": "NPU chart",
        "chart_legend": "AICore / AIVector / HBM / Temp / Power",
        "chart_scale": "scale: AICore 0-100%, AIVector 0-100%, HBM 0-100%, Temp 0-100C, Power 0-300W",
        "quit_hint": "q quit  ·  Ctrl-C stop  ·  refresh {interval:.1f}s",
        "sampling": "sampling…",
        "no_completion": "no completion in window",
        "endpoint": "endpoint",
        "na": "n/a",
    },
    "zh": {
        "subtitle": "vLLM / Orinfer + 昇腾 NPU",
        "concurrency": "活跃",
        "waiting": "等待调度",
        "waiting_hint": "等待≠队列满",
        "wait_reason": "(容量{capacity}/延迟{deferred})",
        "swap": "换出",
        "kv": "KV缓存",
        "prefix_cache": "前缀缓存",
        "throughput": "吞吐",
        "prompt": "输入",
        "generation": "生成",
        "requests": "请求",
        "latency": "延迟",
        "queue": "队列",
        "spec": "投机解码",
        "accept": "接受",
        "preempt": "抢占",
        "success": "成功",
        "total": "累计",
        "in": "入",
        "out": "出",
        "trend": "趋势",
        "running": "运行",
        "throughput_chart_title": "吞吐柱状图",
        "throughput_chart_scale": "最近 30 个采样点 · 独立量程 · tok/s",
        "peak": "峰值",
        "avg": "平均",
        "chart_oldest": "最早",
        "chart_now": "现在",
        "npu_title": "NPU 计算单元 / 显存 / 温度 / 功耗",
        "compact": "紧凑",
        "aicore": "AICore",
        "aivector": "AIVector",
        "hbm": "显存",
        "hbm_bw": "带宽",
        "temp": "温度",
        "power": "功耗",
        "avg_aicore": "平均 AICore",
        "avg_window": "{window:.0f}s 均值",
        "instant": "瞬时",
        "npu_legend": "A=AICore  V=AIVector  BW=HBM带宽  ·  单卡瞬时，合计为最近 {window:.0f}s 均值",
        "max_temp": "最高温度",
        "total_power": "总功耗",
        "offline": "离线",
        "no_npu": "无 NPU 数据",
        "chart_title": "NPU 柱状图",
        "chart_legend": "AICore / AIVector / 显存 / 温度 / 功耗",
        "chart_scale": "量程：AICore 0-100%，AIVector 0-100%，显存 0-100%，温度 0-100℃，功耗 0-300W",
        "quit_hint": "q 退出  ·  Ctrl-C 停止  ·  刷新 {interval:.1f}s",
        "sampling": "采样中…",
        "no_completion": "窗口内无完成",
        "endpoint": "端点",
        "na": "不可用",
    },
}


class Translator:
    def __init__(self, lang: str) -> None:
        self.lang = lang if lang in STRINGS else "en"
        self.table = STRINGS[self.lang]

    def __call__(self, key: str, **kwargs: object) -> str:
        text = self.table.get(key, key)
        return text.format(**kwargs) if kwargs else text


def resolve_lang(value: str) -> str:
    if value and value != "auto":
        return value if value in STRINGS else "en"
    locale = (os.environ.get("LC_ALL") or os.environ.get("LANG") or "").lower()
    return "zh" if locale.startswith("zh") else "en"


@dataclass(frozen=True)
class Theme:
    enabled: bool = True

    def paint(self, text: str, code: str) -> str:
        return f"{code}{text}{RESET}" if self.enabled else text

    def bold(self, text: str) -> str:
        return self.paint(text, BOLD)

    def dim(self, text: str) -> str:
        return self.paint(text, DIM)

    def red(self, text: str) -> str:
        return self.paint(text, RED)

    def green(self, text: str) -> str:
        return self.paint(text, GREEN)

    def yellow(self, text: str) -> str:
        return self.paint(text, YELLOW)


@dataclass
class Endpoint:
    name: str
    url: str
    api_key: str = ""
    max_seqs: int = 0


@dataclass
class ServiceSnapshot:
    name: str
    url: str
    online: bool = False
    error: str = ""
    model: str = ""
    engine: str = "vllm"
    max_seqs: int = 0
    running: int = 0
    waiting: int = 0
    waiting_capacity: int = 0
    waiting_deferred: int = 0
    waiting_reason_available: bool = False
    swapped: int = 0
    kv: float = 0.0
    prompt_tps: float = 0.0
    gen_tps: float = 0.0
    req_tps: float = 0.0
    ttft: float = 0.0
    tpot: float = 0.0
    e2e: float = 0.0
    queue: float = 0.0
    prefill: float = 0.0
    decode: float = 0.0
    itl: float = 0.0
    preempt: int = 0
    mtp: float = 0.0
    success_total: float = 0.0
    prompt_total: float = 0.0
    gen_total: float = 0.0
    cached_prompt_total: float = 0.0
    prefix_cache: float = 0.0
    rate_span: float = 0.0
    rate_window: float = 0.0
    unavailable: List[str] = field(default_factory=list)
    history: List[Tuple[int, float]] = field(default_factory=list)
    throughput_history: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class NpuSnapshot:
    id: int
    name: str
    health: str
    power: float
    temp: int
    aicore: int
    hbm_used: int
    hbm_total: int
    hbm_pct: float
    aivector: Optional[int] = None
    hbm_bw: Optional[float] = None
    usage_sampled_at: float = 0.0


@dataclass
class NpuUsage:
    aicore: Optional[int] = None
    aivector: Optional[int] = None
    hbm_bw: Optional[float] = None


SAMPLE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([^\s]+)(?:\s+\S+)?$"
)
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')

VLLM_METRICS: Dict[str, Tuple[str, ...]] = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "waiting_reason": ("vllm:num_requests_waiting_by_reason",),
    "swapped": ("vllm:num_requests_swapped",),
    "success": (
        "vllm:request_success_total",
        "vllm:e2e_request_latency_seconds_count",
    ),
    "prompt": ("vllm:prompt_tokens_total",),
    "gen": ("vllm:generation_tokens_total",),
    "kv": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "preempt": ("vllm:num_preemptions_total",),
    "draft": ("vllm:spec_decode_num_draft_tokens_total",),
    "accepted": ("vllm:spec_decode_num_accepted_tokens_total",),
    "cached_prompt": (),
    "prefix_rate": ("vllm:gpu_prefix_cache_hit_rate",),
}

ORINFER_METRICS: Dict[str, Tuple[str, ...]] = {
    "running": ("orinfer_requests_running",),
    "waiting": ("orinfer_requests_waiting",),
    "waiting_reason": (),
    "swapped": (),
    "success": (
        "orinfer_request_latency_seconds_count",
        "orinfer_request_finalize_seconds_count",
    ),
    "prompt": ("orinfer_prompt_tokens_total",),
    "gen": ("orinfer_generated_tokens_total",),
    "kv": (),
    "preempt": (),
    "draft": (),
    "accepted": (),
    "cached_prompt": ("orinfer_cached_prompt_tokens_total",),
    "prefix_rate": (),
}

ENGINE_METRICS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "vllm": VLLM_METRICS,
    "orinfer": ORINFER_METRICS,
}

VLLM_HISTOGRAMS: Dict[str, Tuple[str, ...]] = {
    "ttft": ("vllm:time_to_first_token_seconds",),
    "e2e": ("vllm:e2e_request_latency_seconds",),
    "queue": ("vllm:request_queue_time_seconds",),
    "prefill": ("vllm:request_prefill_time_seconds",),
    "decode": ("vllm:request_decode_time_seconds",),
    "tpot": ("vllm:request_time_per_output_token_seconds",),
    "itl": ("vllm:inter_token_latency_seconds",),
}

ORINFER_HISTOGRAMS: Dict[str, Tuple[str, ...]] = {
    "ttft": ("orinfer_request_time_to_first_token_seconds",),
    "e2e": ("orinfer_request_latency_seconds",),
    "queue": ("orinfer_request_queue_seconds",),
    "prefill": ("orinfer_request_prefill_seconds",),
    "decode": ("orinfer_request_decode_seconds",),
    "tpot": (),
    "itl": (),
}

ENGINE_HISTOGRAMS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "vllm": VLLM_HISTOGRAMS,
    "orinfer": ORINFER_HISTOGRAMS,
}


def _unescape_label(value: str) -> str:
    return value.replace('\\"', '"').replace("\\\\", "\\")


def parse_prometheus(text: str) -> Dict[str, List[Tuple[Dict[str, str], float]]]:
    samples: Dict[str, List[Tuple[Dict[str, str], float]]] = collections.defaultdict(list)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = SAMPLE_RE.match(line)
        if not match:
            continue
        labels = {
            key: _unescape_label(value)
            for key, value in LABEL_RE.findall(match.group(2) or "")
        }
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        samples[match.group(1)].append((labels, value))
    return dict(samples)


def metric_sum(
    samples: Dict[str, List[Tuple[Dict[str, str], float]]], *names: str
) -> float:
    for name in names:
        points = samples.get(name)
        if points:
            return sum(value for _labels, value in points)
    return 0.0


def metric_max(
    samples: Dict[str, List[Tuple[Dict[str, str], float]]], *names: str
) -> float:
    for name in names:
        points = samples.get(name)
        if points:
            return max(value for _labels, value in points)
    return 0.0


def metric_model(samples: Dict[str, List[Tuple[Dict[str, str], float]]]) -> str:
    for points in samples.values():
        for labels, _value in points:
            for key in ("model_name", "model"):
                if labels.get(key):
                    return labels[key]
    return ""


def detect_engine(samples: Dict[str, List[Tuple[Dict[str, str], float]]]) -> str:
    if any(name.startswith("orinfer_") for name in samples):
        return "orinfer"
    return "vllm"


def first_metric(
    samples: Dict[str, List[Tuple[Dict[str, str], float]]],
    names: Sequence[str],
) -> str:
    for name in names:
        if name in samples:
            return name
    return ""


def metric_value(
    samples: Dict[str, List[Tuple[Dict[str, str], float]]],
    names: Sequence[str],
) -> Tuple[float, str]:
    name = first_metric(samples, names)
    if not name:
        return 0.0, ""
    return metric_sum(samples, name), name


def metric_label_sum(
    samples: Dict[str, List[Tuple[Dict[str, str], float]]],
    name: str,
    label: str,
    expected: str,
) -> float:
    return sum(
        value
        for labels, value in samples.get(name, [])
        if labels.get(label) == expected
    )


def normalize_metrics_url(url: str) -> str:
    value = url.strip()
    if "://" not in value:
        value = "http://" + value
    parts = urllib.parse.urlsplit(value)
    if not parts.netloc:
        raise ValueError(f"invalid endpoint: {url!r}")
    path = parts.path
    if path in ("", "/"):
        path = "/metrics"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def label_from_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or parts.netloc or "endpoint"
    return f"{host}:{parts.port}" if parts.port else host


def parse_endpoint_spec(spec: str) -> Tuple[str, str]:
    value = spec.strip()
    if not value:
        raise ValueError("empty endpoint")
    if "=" in value and not value.startswith(("http://", "https://")):
        name, raw_url = value.split("=", 1)
    else:
        name, raw_url = "", value
    url = normalize_metrics_url(raw_url)
    name = name.strip() or label_from_url(url)
    return name, url


def fetch_metrics(endpoint: Endpoint, timeout: float) -> str:
    headers = {
        "Accept": "text/plain",
        "User-Agent": f"npu-top/{__version__}",
    }
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"
    request = urllib.request.Request(endpoint.url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        status = getattr(response, "status", 200)
        if status != 200:
            raise RuntimeError(f"HTTP {status}")
        payload = response.read(MAX_METRICS_BYTES + 1)
    if len(payload) > MAX_METRICS_BYTES:
        raise RuntimeError("metrics response is larger than 16 MiB")
    return payload.decode("utf-8", "ignore")


def short_error(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code} {exc.reason}".strip()
    if isinstance(exc, urllib.error.URLError):
        return str(exc.reason)[:160]
    if isinstance(exc, TimeoutError):
        return "request timed out"
    return str(exc)[:160]


def _delta(current: float, previous: float) -> float:
    return max(0.0, current - previous)


def update_rolling_rates(
    history: Deque[Tuple[float, float, float, float]],
    now: float,
    snapshot: ServiceSnapshot,
    window: float,
) -> None:
    current = (snapshot.prompt_total, snapshot.gen_total, snapshot.success_total)
    if history:
        _last_time, last_prompt, last_gen, last_success = history[-1]
        if (
            current[0] < last_prompt
            or current[1] < last_gen
            or current[2] < last_success
        ):
            history.clear()
    history.append((now, *current))
    cutoff = now - max(window, 0.2)
    while len(history) > 2 and history[1][0] < cutoff:
        history.popleft()
    if len(history) < 2:
        snapshot.prompt_tps = 0.0
        snapshot.gen_tps = 0.0
        snapshot.req_tps = 0.0
        snapshot.rate_span = 0.0
        snapshot.rate_window = window
        return
    start_time, start_prompt, start_gen, start_success = history[0]
    span = now - start_time
    if span <= 0:
        return
    snapshot.rate_span = span
    snapshot.rate_window = window
    snapshot.prompt_tps = _delta(snapshot.prompt_total, start_prompt) / span
    snapshot.gen_tps = _delta(snapshot.gen_total, start_gen) / span
    snapshot.req_tps = _delta(snapshot.success_total, start_success) / span


def histogram_average(
    samples: Dict[str, List[Tuple[Dict[str, str], float]]],
    flat: Dict[str, float],
    previous: Optional[Dict[str, float]],
    average_state: Dict[str, float],
    names: Sequence[str],
) -> Tuple[float, bool]:
    base = next(
        (
            name
            for name in names
            if name in samples or name + "_count" in flat or name + "_sum" in flat
        ),
        "",
    )
    if not base:
        return 0.0, False
    count_name = base + "_count"
    sum_name = base + "_sum"
    count = flat.get(count_name, 0.0)
    total = flat.get(sum_name, 0.0)
    value = average_state.get(base, 0.0)
    if count > 0:
        if previous:
            delta_count = count - previous.get(count_name, 0.0)
            delta_sum = total - previous.get(sum_name, 0.0)
            if delta_count > 0 and delta_sum >= 0:
                value = delta_sum / delta_count
            elif count < previous.get(count_name, 0.0):
                value = total / count
            else:
                value = average_state.get(base, total / count)
        else:
            value = total / count
    if value > 0:
        average_state[base] = value
    return value, True


def build_snapshot(
    endpoint: Endpoint,
    text: str,
    previous: Optional[Dict[str, float]],
    dt: float,
    average_state: Dict[str, float],
) -> Tuple[ServiceSnapshot, Dict[str, float]]:
    samples = parse_prometheus(text)
    engine = detect_engine(samples)
    profile = ENGINE_METRICS[engine]
    histograms = ENGINE_HISTOGRAMS[engine]
    flat = {
        name: sum(value for _labels, value in points)
        for name, points in samples.items()
    }
    unavailable: List[str] = []

    running, _ = metric_value(samples, profile["running"])
    waiting, _ = metric_value(samples, profile["waiting"])
    waiting_reason_name = first_metric(samples, profile["waiting_reason"])
    swapped, swapped_name = metric_value(samples, profile["swapped"])
    success_total, success_name = metric_value(samples, profile["success"])
    prompt_total, prompt_name = metric_value(samples, profile["prompt"])
    gen_total, gen_name = metric_value(samples, profile["gen"])

    snapshot = ServiceSnapshot(
        name=endpoint.name,
        url=endpoint.url,
        online=True,
        model=metric_model(samples),
        engine=engine,
        max_seqs=endpoint.max_seqs,
        running=int(running),
        waiting=int(waiting),
        swapped=int(swapped),
        success_total=success_total,
        prompt_total=prompt_total,
        gen_total=gen_total,
    )

    if waiting_reason_name:
        snapshot.waiting_reason_available = True
        snapshot.waiting_capacity = int(
            metric_label_sum(samples, waiting_reason_name, "reason", "capacity")
        )
        snapshot.waiting_deferred = int(
            metric_label_sum(samples, waiting_reason_name, "reason", "deferred")
        )

    if not swapped_name:
        unavailable.append("swapped")
    if not success_name:
        unavailable.append("success")
    if not prompt_name:
        unavailable.append("prompt")
    if not gen_name:
        unavailable.append("generation")

    kv_name = first_metric(samples, profile["kv"])
    if kv_name:
        kv = metric_max(samples, kv_name)
        if kv > 1.5:
            kv /= 100.0
        snapshot.kv = min(1.0, max(0.0, kv))
    else:
        unavailable.append("kv")

    preempt_name = first_metric(samples, profile["preempt"])
    if not preempt_name:
        unavailable.append("preempt")

    draft_name = first_metric(samples, profile["draft"])
    accepted_name = first_metric(samples, profile["accepted"])
    spec_available = bool(draft_name and accepted_name)
    if not spec_available:
        unavailable.append("spec")

    cached_prompt_total, cached_name = metric_value(samples, profile["cached_prompt"])
    snapshot.cached_prompt_total = cached_prompt_total
    if not cached_name:
        unavailable.append("cached_prompt")
    prefix_rate, prefix_name = metric_value(samples, profile["prefix_rate"])
    if prefix_name:
        if prefix_rate > 1.5:
            prefix_rate /= 100.0
        snapshot.prefix_cache = min(1.0, max(0.0, prefix_rate))
    elif cached_name and prompt_name and prompt_total > 0:
        snapshot.prefix_cache = min(1.0, max(0.0, cached_prompt_total / prompt_total))
    else:
        unavailable.append("prefix_cache")

    if previous:
        span = max(dt, 0.001)
        if prompt_name:
            snapshot.prompt_tps = _delta(
                snapshot.prompt_total, previous.get(prompt_name, 0.0)
            ) / span
        if gen_name:
            snapshot.gen_tps = _delta(
                snapshot.gen_total, previous.get(gen_name, 0.0)
            ) / span
        if success_name:
            snapshot.req_tps = _delta(
                snapshot.success_total, previous.get(success_name, 0.0)
            ) / span
        if preempt_name:
            snapshot.preempt = int(
                _delta(
                    flat.get(preempt_name, 0.0),
                    previous.get(preempt_name, 0.0),
                )
            )

    if spec_available:
        drafts = flat.get(draft_name, 0.0)
        accepted = flat.get(accepted_name, 0.0)
        if previous:
            drafts = _delta(drafts, previous.get(draft_name, 0.0))
            accepted = _delta(accepted, previous.get(accepted_name, 0.0))
        if drafts > 0:
            snapshot.mtp = accepted * 100.0 / drafts

    for field_name, names in histograms.items():
        value, available = histogram_average(
            samples, flat, previous, average_state, names
        )
        if not available:
            unavailable.append(field_name)
        setattr(snapshot, field_name, value)

    snapshot.unavailable = unavailable
    return snapshot, flat


class Monitor:
    def __init__(
        self,
        endpoints: Sequence[Endpoint],
        npu_binary: Optional[str],
        timeout: float,
        npu_enabled: bool = True,
        rate_window: float = 10.0,
        usage_window: float = 5.0,
        usage_extra_enabled: bool = True,
        auto_discover: bool = False,
    ) -> None:
        self.endpoints = list(endpoints)
        self.npu_binary = npu_binary
        self.timeout = timeout
        self.npu_enabled = npu_enabled
        self.rate_window = rate_window
        self.previous: Dict[str, Dict[str, float]] = {}
        self.average: Dict[str, Dict[str, float]] = {
            endpoint.name: {} for endpoint in self.endpoints
        }
        self.history: Dict[str, Deque[Tuple[int, float]]] = {
            endpoint.name: collections.deque(maxlen=60) for endpoint in self.endpoints
        }
        self.throughput_history: Dict[str, Deque[Tuple[float, float]]] = {
            endpoint.name: collections.deque(maxlen=60) for endpoint in self.endpoints
        }
        self.counter_history: Dict[
            str, Deque[Tuple[float, float, float, float]]
        ] = {
            endpoint.name: collections.deque(maxlen=600)
            for endpoint in self.endpoints
        }
        self.npu_history: Dict[int, Deque[Tuple[int, float]]] = collections.defaultdict(
            lambda: collections.deque(maxlen=60)
        )
        self.usage_window = max(0.5, usage_window)
        self.usage_extra_enabled = usage_extra_enabled
        self.npu_ids: List[int] = []
        self.npu_extras: Dict[int, NpuUsage] = {}
        self.npu_extras_at = 0.0
        self.npu_usage_history: Dict[
            int, Deque[Tuple[float, int, int, float]]
        ] = collections.defaultdict(lambda: collections.deque(maxlen=120))
        self.npu_sample_interval = max(1.0, min(5.0, self.usage_window / 4.0))
        self.auto_discover = auto_discover
        self.last_discovery = 0.0
        self._npu_lock = threading.Lock()
        self._npu_sample_lock = threading.Lock()
        self._npu_stop = threading.Event()
        self.last_time = time.monotonic()
        if self.npu_enabled and self.usage_extra_enabled:
            threading.Thread(
                target=self._npu_sampler_loop,
                name="npu-top-usages",
                daemon=True,
            ).start()

    def poll(
        self, ensure_extras: bool = False
    ) -> Tuple[List[ServiceSnapshot], List[NpuSnapshot], str]:
        now = time.monotonic()
        if self.auto_discover and now - self.last_discovery >= 30.0:
            self.last_discovery = now
            self._refresh_discovered_endpoints()
        dt = now - self.last_time
        self.last_time = now
        services = [self._poll_service(endpoint, dt) for endpoint in self.endpoints]
        if self.npu_enabled:
            npus, npu_error = read_npus(self.npu_binary, timeout=8.0)
            self.npu_ids = [npu.id for npu in npus]
            if ensure_extras:
                self.sample_npu_extras_once()
            self._apply_npu_extras(npus)
        else:
            npus, npu_error = [], ""
        for npu in npus:
            self.npu_history[npu.id].append((npu.aicore, npu.hbm_pct))
        return services, npus, npu_error

    def _refresh_discovered_endpoints(self) -> None:
        api_key = next(
            (endpoint.api_key for endpoint in self.endpoints if endpoint.api_key), ""
        )
        discovered = discover_services(timeout=0.5, api_key=api_key)
        if not discovered:
            return
        by_port: Dict[int, Endpoint] = {}
        for endpoint in self.endpoints:
            try:
                port = urllib.parse.urlsplit(endpoint.url).port
            except ValueError:
                continue
            if port:
                by_port[port] = endpoint
        for item in discovered:
            endpoint = by_port.get(item.port)
            if endpoint is None:
                continue
            if item.max_seqs > 0:
                endpoint.max_seqs = item.max_seqs

    def _sample_npu_extras(self) -> None:
        ids = list(self.npu_ids) or list(range(8))
        extras = read_npu_extras(self.npu_binary, ids, timeout=4.0)
        if not extras:
            return
        now = time.monotonic()
        with self._npu_lock:
            self.npu_extras = extras
            self.npu_extras_at = now
            for npu_id, usage in extras.items():
                if usage.aicore is None or usage.aivector is None:
                    continue
                self.npu_usage_history[npu_id].append(
                    (now, usage.aicore, usage.aivector, usage.hbm_bw or 0.0)
                )

    def _npu_sampler_loop(self) -> None:
        while not self._npu_stop.is_set():
            if self._npu_sample_lock.acquire(blocking=False):
                try:
                    self._sample_npu_extras()
                finally:
                    self._npu_sample_lock.release()
            self._npu_stop.wait(self.npu_sample_interval)

    def sample_npu_extras_once(self) -> None:
        if not self.npu_enabled or not self.usage_extra_enabled:
            return
        with self._npu_sample_lock:
            if time.monotonic() - self.npu_extras_at < 1.0:
                return
            self._sample_npu_extras()

    def _apply_npu_extras(self, npus: Sequence[NpuSnapshot]) -> None:
        with self._npu_lock:
            extras = dict(self.npu_extras)
            stamp = self.npu_extras_at
        for npu in npus:
            usage = extras.get(npu.id)
            if usage is None:
                continue
            if usage.aicore is not None:
                npu.aicore = usage.aicore
            npu.aivector = usage.aivector
            npu.hbm_bw = usage.hbm_bw
            npu.usage_sampled_at = stamp

    def npu_usage_average(
        self, npu_id: int, window: Optional[float] = None
    ) -> Optional[Tuple[float, float, float, int]]:
        span = self.usage_window if window is None else window
        cutoff = time.monotonic() - span
        with self._npu_lock:
            samples = [
                sample
                for sample in self.npu_usage_history.get(npu_id, ())
                if sample[0] >= cutoff
            ]
        if not samples:
            return None
        count = len(samples)
        return (
            sum(sample[1] for sample in samples) / count,
            sum(sample[2] for sample in samples) / count,
            sum(sample[3] for sample in samples) / count,
            count,
        )

    def _poll_service(self, endpoint: Endpoint, dt: float) -> ServiceSnapshot:
        try:
            text = fetch_metrics(endpoint, self.timeout)
            snapshot, flat = build_snapshot(
                endpoint,
                text,
                self.previous.get(endpoint.name),
                dt,
                self.average[endpoint.name],
            )
            self.previous[endpoint.name] = flat
            update_rolling_rates(
                self.counter_history[endpoint.name],
                time.monotonic(),
                snapshot,
                self.rate_window,
            )
        except Exception as exc:
            self.previous.pop(endpoint.name, None)
            self.counter_history[endpoint.name].clear()
            snapshot = ServiceSnapshot(
                name=endpoint.name,
                url=endpoint.url,
                online=False,
                error=short_error(exc),
                max_seqs=endpoint.max_seqs,
            )
        history = self.history[endpoint.name]
        history.append((snapshot.running, snapshot.gen_tps))
        snapshot.history = list(history)
        throughput = self.throughput_history[endpoint.name]
        throughput.append((snapshot.prompt_tps, snapshot.gen_tps))
        snapshot.throughput_history = list(throughput)
        return snapshot


NPU_HEAD_RE = re.compile(
    r"^\|\s*(\d+)\s+(\S+)\s*\|\s*(\S+)\s*\|\s*([0-9.]+|-|N/A)\s+(-?\d+|-)\s+",
    re.IGNORECASE,
)
NPU_CHIP_RE = re.compile(
    r"^\|\s*\d+\s*\|\s*[0-9A-Fa-f:.]+\s*\|\s*(\d+)\s+(.*)\|\s*$"
)
NPU_USAGE_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 ]*?)\s+Usage Rate\(%\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$"
)


def _to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: str, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _opt_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _opt_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_npu_usage(text: str) -> NpuUsage:
    values: Dict[str, str] = {}
    for line in text.splitlines():
        match = NPU_USAGE_RE.match(line)
        if match:
            values[match.group(1).strip().lower()] = match.group(2)
    return NpuUsage(
        aicore=_opt_int(values.get("aicore")),
        aivector=_opt_int(values.get("aivector")),
        hbm_bw=_opt_float(values.get("hbm bandwidth")),
    )


def parse_npu_info(text: str) -> List[NpuSnapshot]:
    found: Dict[int, NpuSnapshot] = {}
    pending: Optional[NpuSnapshot] = None
    for line in text.splitlines():
        head = NPU_HEAD_RE.match(line)
        if head:
            pending = NpuSnapshot(
                id=_to_int(head.group(1)),
                name=head.group(2),
                health=head.group(3),
                power=_to_float(head.group(4)),
                temp=_to_int(head.group(5)),
                aicore=0,
                hbm_used=0,
                hbm_total=0,
                hbm_pct=0.0,
            )
            continue
        chip = NPU_CHIP_RE.match(line)
        if chip and pending is not None:
            pairs = re.findall(r"(\d+)\s*/\s*(\d+)", chip.group(2))
            if not pairs:
                continue
            used, total = (int(part) for part in pairs[-1])
            pending.aicore = _to_int(chip.group(1))
            pending.hbm_used = used
            pending.hbm_total = total
            pending.hbm_pct = used * 100.0 / total if total else 0.0
            found.setdefault(pending.id, pending)
            pending = None
    return [found[key] for key in sorted(found)]


def read_npus(binary: Optional[str], timeout: float = 8.0) -> Tuple[List[NpuSnapshot], str]:
    executable = shutil.which(binary) if binary else shutil.which("npu-smi")
    if not executable:
        return [], "npu-smi not found (install the Ascend driver tools or use --no-npu)"
    try:
        process = subprocess.run(
            [executable, "info"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return [], "npu-smi timed out"
    except OSError as exc:
        return [], f"npu-smi failed: {exc}"
    output = process.stdout or ""
    if process.returncode != 0 and not output:
        detail = (process.stderr or "").strip().splitlines()
        return [], f"npu-smi exited {process.returncode}" + (f": {detail[0][:120]}" if detail else "")
    npus = parse_npu_info(output)
    if not npus:
        return [], "npu-smi returned no parsable NPU rows"
    return npus, ""


def read_npu_usage(
    executable: str, npu_id: int, chip: int = 0, timeout: float = 4.0
) -> Optional[NpuUsage]:
    try:
        process = subprocess.run(
            [
                executable,
                "info",
                "-t",
                "usages",
                "-i",
                str(npu_id),
                "-c",
                str(chip),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    output = process.stdout or ""
    if process.returncode != 0 and not output:
        return None
    usage = parse_npu_usage(output)
    if usage.aicore is None and usage.aivector is None and usage.hbm_bw is None:
        return None
    return usage


def read_npu_extras(
    binary: Optional[str], npu_ids: Sequence[int], timeout: float = 4.0
) -> Dict[int, NpuUsage]:
    executable = shutil.which(binary) if binary else shutil.which("npu-smi")
    if not executable:
        return {}
    ids = list(dict.fromkeys(int(npu_id) for npu_id in npu_ids))
    if not ids:
        return {}
    results: Dict[int, NpuUsage] = {}
    workers = max(1, min(8, len(ids)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(read_npu_usage, executable, npu_id, 0, timeout): npu_id
            for npu_id in ids
        }
        for future in as_completed(futures):
            npu_id = futures[future]
            try:
                usage = future.result()
            except Exception:
                usage = None
            if usage is not None:
                results[npu_id] = usage
    return results


def bar(ratio: float, width: int = 16) -> str:
    ratio = max(0.0, min(1.0, ratio))
    filled = int(round(ratio * width))
    return "█" * filled + "░" * (width - filled)


def ratio_color(ratio: float) -> str:
    if ratio >= 0.9:
        return RED
    if ratio >= 0.7:
        return YELLOW
    return GREEN


def colored_bar(ratio: float, width: int, theme: Theme) -> str:
    return theme.paint(bar(ratio, width), ratio_color(ratio))


def temp_color(value: int) -> str:
    if value >= 75:
        return RED
    if value >= 65:
        return YELLOW
    return GREEN


def power_color(value: float) -> str:
    if value >= 250:
        return RED
    if value >= 200:
        return YELLOW
    return GREEN


def sparkline(values: Sequence[float], width: int = 24, ceiling: Optional[float] = None) -> str:
    points = list(values)[-width:]
    if not points:
        return ""
    top = ceiling if ceiling is not None else max(points)
    top = top or 1.0
    return "".join(
        SPARK[min(len(SPARK) - 1, int(max(0.0, value) / top * (len(SPARK) - 1)))]
        for value in points
    )


def fmt_count(value: float) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"


def fmt_rate(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 10_000:
        return f"{value / 1_000:.1f}K"
    if value >= 1_000:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def fmt_sec(value: float) -> str:
    if value <= 0:
        return "-"
    if value < 1:
        return f"{value * 1000:.0f}ms"
    return f"{value:.2f}s"


def truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(0, width - 1)] + "…"


def _bar_grid(
    values: Sequence[float],
    width: int,
    height: int,
    bar_width: int,
    gap: int,
) -> List[List[str]]:
    top = max(values) if values else 0.0
    top = top or 1.0
    step = bar_width + gap
    max_bars = max(1, (width + gap) // step)
    recent = list(values)[-max_bars:]
    offset = width - (len(recent) * step - gap)
    grid = [[" "] * width for _ in range(height)]

    def filled_rows(value: float) -> int:
        ratio = max(0.0, min(1.0, value / top))
        filled = int(round(ratio * height))
        if value > 0 and filled == 0:
            filled = 1
        return filled

    for index, value in enumerate(recent):
        x = offset + index * step
        filled = filled_rows(value)
        for row in range(height - filled, height):
            for column in range(x, x + bar_width):
                grid[row][column] = "█"
    return grid


def render_throughput_chart(
    history: Sequence[Tuple[float, float]],
    t: Translator,
    theme: Theme,
    width: int,
) -> List[str]:
    if not history:
        return []
    bar_width = 3 if width >= 128 else 2
    gap = 1
    max_bars = max(8, min(30, (width - 14 + gap) // (bar_width + gap)))
    plot_width = max_bars * (bar_width + gap) - gap
    height = 5
    lines = [
        f"{theme.bold(t('throughput_chart_title'))}  "
        f"{theme.dim(t('throughput_chart_scale'))}"
    ]

    def panel(label: str, values: Sequence[float], color: str) -> List[str]:
        top = max(values) if values else 0.0
        top = top or 1.0
        avg = sum(values) / len(values) if values else 0.0
        result = [
            f"{theme.bold(label)}  tok/s  "
            f"{theme.dim(t('peak'))} {fmt_rate(top)}  "
            f"{theme.dim(t('avg'))} {fmt_rate(avg)}"
        ]
        grid = _bar_grid(values, plot_width, height, bar_width, gap)
        for row in range(height):
            if row == 0:
                prefix = f"{fmt_rate(top):>8} ┤"
            elif row == height - 1:
                prefix = f"{0:>8} ┤"
            elif row == height // 2:
                prefix = f"{fmt_rate(top / 2):>8} │"
            else:
                prefix = " " * 8 + " │"
            result.append(theme.dim(prefix) + theme.paint("".join(grid[row]), color))
        result.append(theme.dim(" " * 8 + " └" + "─" * plot_width))
        oldest = t("chart_oldest")
        now = t("chart_now")
        label_gap = max(1, plot_width - len(oldest) - len(now))
        result.append(theme.dim(" " * 10 + oldest + " " * label_gap + now))
        return result

    lines.extend(panel(t("prompt"), [point[0] for point in history], CYAN))
    lines.extend(panel(t("generation"), [point[1] for point in history], GREEN))
    return lines


def render_service(
    snapshot: ServiceSnapshot,
    t: Translator,
    theme: Theme,
    spark: bool = False,
    width: int = 100,
) -> List[str]:
    url_width = width - len(snapshot.name) - len(snapshot.model) - len(snapshot.engine) - 10
    url = truncate(snapshot.url, max(20, url_width))
    model_text = (
        f"  {snapshot.model}"
        if snapshot.model and snapshot.model != snapshot.name
        else ""
    )
    lines = [
        f"{theme.bold(snapshot.name)}{model_text}  "
        f"{theme.dim(snapshot.engine)}  {theme.dim(url)}"
    ]
    if not snapshot.online:
        detail = f": {snapshot.error}" if snapshot.error else ""
        lines.append(f"  {theme.red(t('offline'))}{detail}")
        return lines

    na = t("na")
    if snapshot.max_seqs > 0:
        ratio = snapshot.running / snapshot.max_seqs
        concurrency = (
            f"{colored_bar(ratio, 16, theme)} {snapshot.running}/{snapshot.max_seqs}"
        )
    else:
        concurrency = str(snapshot.running)
    waiting = theme.paint(str(snapshot.waiting), RED if snapshot.waiting else GREEN)
    if snapshot.waiting_reason_available and snapshot.waiting > 0:
        waiting += " " + theme.dim(
            t(
                "wait_reason",
                capacity=snapshot.waiting_capacity,
                deferred=snapshot.waiting_deferred,
            )
        )
    if "kv" in snapshot.unavailable:
        kv = theme.dim(na)
    else:
        kv = f"{colored_bar(snapshot.kv, 12, theme)} {snapshot.kv * 100:5.1f}%"
    line = (
        f"  {t('concurrency')}  {concurrency}"
        f"   {t('waiting')} {waiting}"
        f"   {t('kv')} {kv}"
    )
    if snapshot.swapped and "swapped" not in snapshot.unavailable:
        line += f"   {t('swap')} {snapshot.swapped}"
    if (
        snapshot.waiting > 0
        and (snapshot.max_seqs <= 0 or snapshot.running < snapshot.max_seqs)
        and width >= 96
    ):
        line += "  " + theme.dim(t("waiting_hint"))
    lines.append(line)

    prompt_rate = (
        f"{snapshot.prompt_tps:8.1f} tok/s"
        if "prompt" not in snapshot.unavailable
        else na
    )
    generation_rate = (
        f"{snapshot.gen_tps:8.1f} tok/s"
        if "generation" not in snapshot.unavailable
        else na
    )
    request_rate = (
        f"{snapshot.req_tps:5.2f}/s"
        if "success" not in snapshot.unavailable
        else na
    )
    throughput_label = t("throughput")
    if snapshot.rate_window >= 2:
        if snapshot.rate_span <= 0:
            window_label = f"0/{snapshot.rate_window:.0f}s"
        elif snapshot.rate_span + 1.0 < snapshot.rate_window:
            window_label = f"{snapshot.rate_span:.0f}/{snapshot.rate_window:.0f}s"
        else:
            window_label = f"{snapshot.rate_window:.0f}s"
        throughput_label += f"({window_label})"
    throughput_line = (
        f"  {throughput_label}  {t('prompt')} {prompt_rate}"
        f"   {t('generation')} {generation_rate}"
        f"   {t('requests')} {request_rate}"
    )
    if snapshot.engine == "orinfer" and width >= 92:
        if snapshot.rate_span < min(2.0, snapshot.rate_window or 2.0):
            throughput_line += "  " + theme.dim(t("sampling"))
        elif snapshot.prompt_tps == 0 and snapshot.gen_tps == 0:
            throughput_line += "  " + theme.dim(t("no_completion"))
    lines.append(throughput_line)
    ttft = fmt_sec(snapshot.ttft) if "ttft" not in snapshot.unavailable else na
    tpot = fmt_sec(snapshot.tpot) if "tpot" not in snapshot.unavailable else na
    e2e = fmt_sec(snapshot.e2e) if "e2e" not in snapshot.unavailable else na
    queue = fmt_sec(snapshot.queue) if "queue" not in snapshot.unavailable else na
    lines.append(
        f"  {t('latency')}  TTFT {ttft:>7}"
        f"  TPOT {tpot:>7}"
        f"  E2E {e2e:>7}"
        f"  {t('queue')} {queue:>7}"
    )

    if "spec" in snapshot.unavailable:
        mtp = na
    else:
        mtp = f"{snapshot.mtp:5.1f}%" if snapshot.mtp > 0 else "-"
    preempt = str(snapshot.preempt) if "preempt" not in snapshot.unavailable else na
    success = (
        fmt_count(snapshot.success_total)
        if "success" not in snapshot.unavailable
        else na
    )
    prompt_total = (
        fmt_count(snapshot.prompt_total)
        if "prompt" not in snapshot.unavailable
        else na
    )
    gen_total = (
        fmt_count(snapshot.gen_total)
        if "generation" not in snapshot.unavailable
        else na
    )
    lines.append(
        f"  {t('spec')} {t('accept')} {mtp:>6}"
        f"   {t('preempt')} {preempt}"
        f"   {t('success')} {success}"
        f"   {t('total')} {t('in')} {prompt_total}"
        f" / {t('out')} {gen_total}"
    )
    if "prefix_cache" not in snapshot.unavailable:
        lines.append(f"  {t('prefix_cache')} {snapshot.prefix_cache * 100:5.1f}%")
    if spark and snapshot.history:
        running_curve = sparkline([point[0] for point in snapshot.history], 24)
        generation_curve = sparkline([point[1] for point in snapshot.history], 24)
        trend = (
            t("trend")
            + "  "
            + t("running")
            + " "
            + running_curve
            + "  "
            + t("generation")
            + " "
            + generation_curve
        )
        lines.append(f"  {theme.dim(trend)}")
    return lines


def split_service_lines(
    snapshot: ServiceSnapshot,
    lines: Sequence[str],
    spark: bool = False,
) -> List[List[str]]:
    """Split rendered service lines into priority groups.

    The order produced by render_service is stable: identity, concurrency,
    throughput, latency, counters, optional prefix cache, optional trend.
    The TUI uses the groups to keep the two most important lines visible when
    the terminal is shorter than the full frame.
    """
    if not snapshot.online or len(lines) <= 2:
        return [[line] for line in lines]
    groups = [[line] for line in lines[:5]]
    index = 5
    if "prefix_cache" not in snapshot.unavailable and index < len(lines):
        groups.append([lines[index]])
        index += 1
    if spark and snapshot.history and index < len(lines):
        groups.append([lines[index]])
        index += 1
    while index < len(lines):
        groups.append([lines[index]])
        index += 1
    return groups


def render_npus(
    npus: Sequence[NpuSnapshot],
    npu_error: str,
    history: Dict[int, Deque[Tuple[int, float]]],
    t: Translator,
    theme: Theme,
    spark: bool = False,
    averages: Optional[Dict[int, Tuple[float, float, float, int]]] = None,
    usage_window: float = 5.0,
) -> List[str]:
    lines = [
        theme.bold(t("npu_title")),
        "  " + theme.dim(t("npu_legend", window=usage_window)),
    ]
    if not npus:
        lines.append(f"  {theme.red(npu_error or t('no_npu'))}")
        return lines
    for npu in npus:
        temp = theme.paint(f"{npu.temp:2d}C", temp_color(npu.temp))
        power = theme.paint(f"{npu.power:5.1f}W", power_color(npu.power))
        health = npu.health if npu.health == "OK" else theme.red(npu.health)
        aivector_text = f"{npu.aivector:3d}%" if npu.aivector is not None else " -- "
        aivector_ratio = (npu.aivector or 0) / 100.0
        hbm_bw_text = f"{npu.hbm_bw:4.1f}%" if npu.hbm_bw is not None else "  -- "
        hbm_bw_ratio = (npu.hbm_bw or 0.0) / 100.0
        extra = ""
        if spark:
            extra = f"  {theme.dim(sparkline([p[0] for p in history[npu.id]], 10, ceiling=100))}"
        lines.append(
            f"  NPU{npu.id:<2} {truncate(npu.name, 9):<9} {health:<5}"
            f"  A {colored_bar(npu.aicore / 100.0, 6, theme)} {npu.aicore:3d}%"
            f"  V {colored_bar(aivector_ratio, 6, theme)} {aivector_text}"
            f"  {t('hbm')} {colored_bar(npu.hbm_pct / 100.0, 8, theme)} {npu.hbm_pct:5.1f}%"
            f"  {t('hbm_bw')} {colored_bar(hbm_bw_ratio, 4, theme)} {hbm_bw_text}"
            f"  {temp} {power}{extra}"
        )
    total_used = sum(npu.hbm_used for npu in npus)
    total_mem = sum(npu.hbm_total for npu in npus)
    average_rows = [
        averages[npu.id] for npu in npus if averages and npu.id in averages
    ]
    if average_rows:
        avg_aicore = sum(row[0] for row in average_rows) / len(average_rows)
        avg_aivector = sum(row[1] for row in average_rows) / len(average_rows)
        avg_hbm_bw = sum(row[2] for row in average_rows) / len(average_rows)
        average_tag = t("avg_window", window=usage_window)
    else:
        avg_aicore = sum(npu.aicore for npu in npus) / len(npus)
        aivector_values = [
            npu.aivector for npu in npus if npu.aivector is not None
        ]
        avg_aivector = (
            sum(aivector_values) / len(aivector_values) if aivector_values else None
        )
        hbm_bw_values = [npu.hbm_bw for npu in npus if npu.hbm_bw is not None]
        avg_hbm_bw = (
            sum(hbm_bw_values) / len(hbm_bw_values) if hbm_bw_values else None
        )
        average_tag = t("instant")
    avg_aivector_text = (
        f"{avg_aivector:3.0f}%" if avg_aivector is not None else " -- "
    )
    avg_hbm_bw_text = f"{avg_hbm_bw:4.1f}%" if avg_hbm_bw is not None else "  -- "
    max_temp = max(npu.temp for npu in npus)
    total_power = sum(npu.power for npu in npus)
    hbm_pct = total_used * 100.0 / total_mem if total_mem else 0.0
    lines.append(
        f"  {t('total')}  {average_tag}"
        f"  A {avg_aicore:3.0f}%  V {avg_aivector_text}  {t('hbm_bw')} {avg_hbm_bw_text}"
        f"   {t('hbm')} {hbm_pct:5.1f}% ({total_used / 1024:5.1f}/{total_mem / 1024:5.1f}G)"
        f"   {max_temp}C {total_power:.0f}W"
    )
    bad = [npu for npu in npus if npu.health != "OK"]
    if bad:
        lines.append(
            "  " + theme.red("abnormal: " + ", ".join(f"NPU{npu.id}={npu.health}" for npu in bad))
        )
    return lines


def render_npus_compact(
    npus: Sequence[NpuSnapshot],
    npu_error: str,
    t: Translator,
    theme: Theme,
    width: int,
) -> List[str]:
    """Compact NPU block used when the full eight-card layout cannot fit."""
    lines = [theme.bold(t("npu_title")) + "  " + theme.dim(t("compact"))]
    if not npus:
        lines.append(f"  {theme.red(npu_error or t('no_npu'))}")
        return lines
    row = ""
    for npu in npus:
        state = "" if npu.health == "OK" else "!"
        aivector = f"{npu.aivector:3d}" if npu.aivector is not None else " --"
        hbm_bw = f"{npu.hbm_bw:3.0f}" if npu.hbm_bw is not None else " --"
        cell = (
            f"N{npu.id}{state} A{npu.aicore:3d}/V{aivector} "
            f"H{npu.hbm_pct:4.0f}/BW{hbm_bw} {npu.temp:2d}C/{npu.power:4.0f}W"
        )
        if row and len(row) + 2 + len(cell) > width - 2:
            lines.append("  " + row)
            row = cell
        else:
            row = cell if not row else row + "  " + cell
    if row:
        lines.append("  " + row)
    total_used = sum(npu.hbm_used for npu in npus)
    total_mem = sum(npu.hbm_total for npu in npus)
    avg_aicore = sum(npu.aicore for npu in npus) / len(npus)
    aivector_values = [npu.aivector for npu in npus if npu.aivector is not None]
    avg_aivector = (
        sum(aivector_values) / len(aivector_values) if aivector_values else None
    )
    hbm_bw_values = [npu.hbm_bw for npu in npus if npu.hbm_bw is not None]
    avg_hbm_bw = (
        sum(hbm_bw_values) / len(hbm_bw_values) if hbm_bw_values else None
    )
    aivector_text = f"{avg_aivector:3.0f}" if avg_aivector is not None else " --"
    hbm_bw_text = f"{avg_hbm_bw:3.0f}" if avg_hbm_bw is not None else " --"
    max_temp = max(npu.temp for npu in npus)
    total_power = sum(npu.power for npu in npus)
    hbm_pct = total_used * 100.0 / total_mem if total_mem else 0.0
    lines.append(
        f"  {t('total')}  A{avg_aicore:3.0f}/V{aivector_text}/BW{hbm_bw_text}"
        f"  {t('hbm')} {hbm_pct:5.1f}%  {max_temp}C {total_power:.0f}W"
    )
    return lines


def render_npus_summary(
    npus: Sequence[NpuSnapshot],
    npu_error: str,
    t: Translator,
    theme: Theme,
    width: int = 100,
) -> List[str]:
    """Single-line NPU fallback for very short terminals."""
    if not npus:
        return [
            f"  {theme.bold('NPU')} {theme.red(npu_error or t('no_npu'))}"
        ]
    cells = ""
    if width >= 90:
        cells = (
            " ".join(
                f"N{npu.id}:{npu.aicore}/"
                f"{npu.aivector if npu.aivector is not None else '-'}"
                for npu in npus
            )
            + "  "
        )
    total_used = sum(npu.hbm_used for npu in npus)
    total_mem = sum(npu.hbm_total for npu in npus)
    max_temp = max(npu.temp for npu in npus)
    total_power = sum(npu.power for npu in npus)
    hbm_pct = total_used * 100.0 / total_mem if total_mem else 0.0
    return [
        f"  {theme.bold('NPU')} {cells}"
        f"  {t('hbm')} {hbm_pct:5.1f}%  {t('max_temp')} {max_temp}C"
        f"  {t('total_power')} {total_power:.0f}W"
    ]


def render_chart(npus: Sequence[NpuSnapshot], t: Translator, theme: Theme, width: int) -> List[str]:
    items = list(npus)[:8]
    if not items:
        return []
    metrics = (
        ("aicore", t("aicore"), 100.0, CYAN),
        ("aivector", t("aivector"), 100.0, BLUE),
        ("hbm", t("hbm"), 100.0, MAGENTA),
        ("temp", t("temp"), 100.0, YELLOW),
        ("power", t("power"), 300.0, GREEN),
    )
    height = 8
    bar_width = 2 if width >= 120 else 1
    group_width = len(metrics) * bar_width + len(metrics) - 1
    gap = "  "
    lines = [
        f"{theme.bold(t('chart_title'))}  {theme.dim(t('chart_legend'))}",
        f"{theme.dim(t('chart_scale'))}",
    ]
    for level in range(height, 0, -1):
        if level == height or level % 2 == 0:
            axis = f"{level * 100 // height:3d}% ┤"
        else:
            axis = "     │"
        groups = []
        for npu in items:
            values = {
                "aicore": float(npu.aicore),
                "aivector": float(npu.aivector or 0),
                "hbm": float(npu.hbm_pct),
                "temp": float(npu.temp),
                "power": float(npu.power),
            }
            blocks = []
            for key, _label, top, color in metrics:
                filled = values[key] * height / top >= level
                block = "█" * bar_width if filled else " " * bar_width
                blocks.append(theme.paint(block, color))
            groups.append(" ".join(blocks))
        lines.append(axis + " " + gap.join(groups))
    chart_width = len(items) * group_width + (len(items) - 1) * len(gap)
    lines.append("     └" + "─" * (chart_width + 1))
    labels = [("#" + str(npu.id)).center(group_width) for npu in items]
    lines.append("       " + gap.join(labels))
    return lines


def default_config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "npu-top" / "config.json"


def load_config(path: Optional[str], explicit: bool) -> Dict[str, object]:
    config_path = Path(path).expanduser() if path else default_config_path()
    if not config_path.exists():
        if explicit:
            raise SystemExit(f"npu-top: config not found: {config_path}")
        return {}
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"npu-top: cannot read {config_path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"npu-top: invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"npu-top: config root must be a JSON object: {config_path}")
    return data


def read_api_key_file(path: str, env_name: str = "") -> str:
    """Read a bearer token from a raw token file or a dotenv-style file."""
    try:
        text = Path(path).expanduser().read_text(encoding="utf-8")
    except OSError:
        return ""
    entries: List[Tuple[str, str]] = []
    raw_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            name, value = line.split("=", 1)
            entries.append((name.strip(), value.strip().strip("'\"")))
        else:
            raw_lines.append(line.strip("'\""))
    if env_name:
        for name, value in entries:
            if name == env_name:
                return value
        return raw_lines[0] if raw_lines and not entries else ""
    if entries:
        return entries[0][1]
    return raw_lines[0] if raw_lines else ""


def resolve_api_key(
    args: argparse.Namespace,
    config: Dict[str, object],
    item: Optional[Dict[str, object]] = None,
) -> str:
    """Resolve a token with CLI > endpoint > global precedence."""
    item = item or {}
    env_name = str(item.get("api_key_env") or config.get("api_key_env") or "")
    file_path = str(item.get("api_key_file") or config.get("api_key_file") or "")
    key = read_api_key_file(file_path, env_name) if file_path else ""
    if not key and env_name:
        key = os.environ.get(env_name, "")
    if not key:
        key = os.environ.get("NPU_TOP_API_KEY", "")
    if getattr(args, "api_key", None):
        key = str(args.api_key)
    return key


@dataclass
class DiscoveredService:
    pid: int
    engine: str
    host: str
    port: int
    max_seqs: int = 0
    model: str = ""


def _read_cmdline(pid: int) -> List[str]:
    if os.name == "nt":
        return []
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def _arg_value(args: Sequence[str], names: Sequence[str]) -> Optional[str]:
    for index, arg in enumerate(args):
        for name in names:
            if arg == name and index + 1 < len(args):
                return args[index + 1]
            if arg.startswith(name + "="):
                return arg.split("=", 1)[1]
    return None


def _parse_listen(value: str) -> Tuple[str, Optional[int]]:
    text = value.strip()
    if not text:
        return "127.0.0.1", None
    if ":" in text:
        host, port_text = text.rsplit(":", 1)
        host = host.strip().strip("[]") or "127.0.0.1"
        try:
            port = int(port_text)
        except ValueError:
            port = None
        return host, port
    try:
        return "127.0.0.1", int(text)
    except ValueError:
        return "127.0.0.1", None


def _service_from_cmdline(
    pid: int, args: Sequence[str]
) -> Optional[DiscoveredService]:
    joined = " ".join(args)
    if "vllm" in joined and "serve" in args:
        engine = "vllm"
    elif "orinfer" in joined and "serve" in joined:
        engine = "orinfer"
    else:
        return None
    port_text = _arg_value(args, ("--port",))
    listen_text = _arg_value(args, ("--listen", "--bind", "--addr"))
    host = _arg_value(args, ("--host", "--hostname")) or ""
    port: Optional[int] = None
    if port_text:
        try:
            port = int(port_text)
        except ValueError:
            port = None
    if port is None and listen_text:
        listen_host, listen_port = _parse_listen(listen_text)
        port = listen_port
        if not host:
            host = listen_host
    if port is None:
        return None
    if not host:
        host = "127.0.0.1"
    if host in ("0.0.0.0", "::", "[::]"):
        host = "127.0.0.1"
    max_text = _arg_value(
        args,
        (
            "--max-num-seqs",
            "--max-active-requests",
            "--max-running-requests",
            "--max-num-running-requests",
        ),
    )
    max_seqs = 0
    if max_text:
        try:
            max_seqs = max(0, int(max_text))
        except ValueError:
            max_seqs = 0
    model = _arg_value(args, ("--served-model-name", "--model", "-m")) or ""
    if model.startswith("/") or model.startswith("."):
        model = ""
    return DiscoveredService(
        pid=pid,
        engine=engine,
        host=host,
        port=port,
        max_seqs=max_seqs,
        model=model,
    )


def _probe_metrics(
    host: str, port: int, timeout: float = 1.0, api_key: str = ""
) -> Tuple[str, str]:
    url = f"http://{host}:{port}/metrics"
    headers = {"User-Agent": f"npu-top/{__version__}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read(2 * 1024 * 1024)
    except Exception:
        return "", ""
    text = payload.decode("utf-8", "ignore")
    if "orinfer_" in text:
        return "orinfer", text
    if "vllm:" in text:
        return "vllm", text
    return "", text


def _metric_model_name(text: str) -> str:
    match = re.search(r'\bmodel_name="([^"]+)"', text)
    if match:
        return match.group(1)
    match = re.search(r'\bmodel="([^"]+)"', text)
    return match.group(1) if match else ""


def discover_services(timeout: float = 1.0, api_key: str = "") -> List[DiscoveredService]:
    if os.name == "nt":
        return []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return []
    discovered: Dict[int, DiscoveredService] = {}
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        item = _service_from_cmdline(pid, _read_cmdline(pid))
        if item is None or item.port in discovered:
            continue
        engine, text = _probe_metrics(item.host, item.port, timeout, api_key)
        if not engine:
            continue
        item.engine = engine
        item.model = _metric_model_name(text) or item.model
        discovered[item.port] = item
    return sorted(discovered.values(), key=lambda item: item.port)


def build_endpoints(args: argparse.Namespace, config: Dict[str, object]) -> List[Endpoint]:
    raw = args.endpoint if args.endpoint else config.get("endpoints")
    if raw is None:
        items: List[object] = [DEFAULT_ENDPOINT]
    elif isinstance(raw, list):
        items = list(raw)
    else:
        raise SystemExit("npu-top: endpoints must be a list")
    if not items:
        raise SystemExit("npu-top: at least one endpoint is required")

    try:
        global_max = (
            args.max_seqs
            if args.max_seqs is not None
            else int(config.get("max_seqs", 0) or 0)
        )
    except (TypeError, ValueError) as exc:
        raise SystemExit("npu-top: max_seqs must be an integer") from exc
    if global_max < 0:
        raise SystemExit("npu-top: max_seqs must be >= 0")

    global_key = resolve_api_key(args, config)

    use_auto = (
        not args.endpoint
        and not getattr(args, "no_auto", False)
        and (
            bool(getattr(args, "auto", False))
            or bool(config.get("auto_discover", False))
        )
    )
    if use_auto:
        discovered = discover_services(api_key=global_key)
        if discovered:
            auto_endpoints: List[Endpoint] = []
            auto_seen: Dict[str, int] = collections.defaultdict(int)
            for item in discovered:
                base = item.model or f"{item.engine}-{item.port}"
                auto_seen[base] += 1
                name = base if auto_seen[base] == 1 else f"{base}-{item.port}"
                auto_endpoints.append(
                    Endpoint(
                        name=name,
                        url=f"http://{item.host}:{item.port}/metrics",
                        api_key=global_key,
                        max_seqs=item.max_seqs or global_max,
                    )
                )
            return auto_endpoints
        if getattr(args, "auto", False):
            print(
                "npu-top: no vLLM/Orinfer metrics endpoint discovered; "
                "using configured endpoints",
                file=sys.stderr,
            )

    endpoints: List[Endpoint] = []
    seen: Dict[str, int] = collections.defaultdict(int)
    for item in items:
        if isinstance(item, str):
            try:
                name, url = parse_endpoint_spec(item)
            except ValueError as exc:
                raise SystemExit(f"npu-top: {exc}") from exc
            key = global_key
            max_seqs = global_max
        elif isinstance(item, dict):
            raw_url = item.get("url")
            if not isinstance(raw_url, str) or not raw_url.strip():
                raise SystemExit("npu-top: every config endpoint needs a url")
            try:
                url = normalize_metrics_url(raw_url)
            except ValueError as exc:
                raise SystemExit(f"npu-top: {exc}") from exc
            name = str(item.get("name") or label_from_url(url)).strip()
            key = resolve_api_key(args, config, item)
            try:
                max_seqs = (
                    args.max_seqs
                    if args.max_seqs is not None
                    else int(item.get("max_seqs", global_max) or 0)
                )
            except (TypeError, ValueError) as exc:
                raise SystemExit("npu-top: endpoint max_seqs must be an integer") from exc
        else:
            raise SystemExit("npu-top: endpoints must contain strings or objects")
        if max_seqs < 0:
            raise SystemExit(f"npu-top: max_seqs for {name} must be >= 0")
        seen[name] += 1
        if seen[name] > 1:
            name = f"{name}-{seen[name]}"
        endpoints.append(Endpoint(name=name, url=url, api_key=key, max_seqs=max_seqs))
    return endpoints


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="npu-top",
        description="Tiny zero-dependency dashboard for vLLM/Orinfer metrics and Ascend NPU.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  npu-top\n"
            "  npu-top -e ds41=http://127.0.0.1:8000 --max-seqs 32 --spark\n"
            "  npu-top -e deepseek=http://127.0.0.1:8900 --max-seqs 32 --spark --throughput-chart\n"
            "  npu-top -e a=http://127.0.0.1:8000 -e b=http://127.0.0.1:8001\n"
            "  npu-top --auto\n"
            "  npu-top --discover\n"
            "  npu-top --once --json\n"
            "  npu-top --no-npu --once\n"
        ),
    )
    parser.add_argument(
        "-e",
        "--endpoint",
        action="append",
        metavar="[NAME=]URL",
        help="vLLM/Orinfer metrics URL; repeat for multiple services (default: %s)"
        % DEFAULT_ENDPOINT,
    )
    parser.add_argument("--config", metavar="PATH", help="JSON config (default: ~/.config/npu-top/config.json)")
    auto_group = parser.add_mutually_exclusive_group()
    auto_group.add_argument(
        "--auto",
        action="store_true",
        help="discover local vLLM/Orinfer services from /proc and their metrics",
    )
    auto_group.add_argument(
        "--no-auto",
        action="store_true",
        help="disable auto discovery even if config enables it",
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="list discovered local inference services and exit",
    )
    parser.add_argument(
        "--api-key", help="vLLM/Orinfer bearer token; prefer NPU_TOP_API_KEY"
    )
    parser.add_argument(
        "--max-seqs",
        type=nonnegative_int,
        help="max concurrent requests (vLLM --max-num-seqs / Orinfer --max-active-requests)",
    )
    parser.add_argument("--interval", type=positive_float, help="refresh interval in seconds (default: 1.0)")
    parser.add_argument("--timeout", type=positive_float, help="HTTP timeout in seconds (default: 3.0)")
    parser.add_argument("--once", action="store_true", help="print one frame and exit")
    parser.add_argument("--json", action="store_true", help="print one JSON snapshot and exit")
    parser.add_argument("--no-warmup", action="store_true", help="skip the second sample used for rates")
    parser.add_argument(
        "--warmup",
        type=positive_float,
        metavar="SECONDS",
        help="one-shot sampling window for rates (default: 3s vLLM / 20s Orinfer)",
    )
    parser.add_argument(
        "--rate-window",
        type=positive_float,
        metavar="SECONDS",
        help="rolling window for token/request rates (default: 10.0)",
    )
    parser.add_argument(
        "--usage-window",
        type=positive_float,
        metavar="SECONDS",
        help="rolling window for AICore/AIVector/HBM-bandwidth averages (default: 5.0)",
    )
    parser.add_argument(
        "--no-usage-extra",
        action="store_true",
        help="skip per-card npu-smi usages (AIVector / HBM bandwidth)",
    )
    parser.add_argument("--spark", action="store_true", help="show sparklines")
    parser.add_argument(
        "--throughput-chart",
        action="store_true",
        help="show input/generation throughput bar charts",
    )
    parser.add_argument("--chart", action="store_true", help="show the 8-NPU grouped bar chart")
    parser.add_argument("--no-npu", action="store_true", help="skip npu-smi")
    parser.add_argument("--npu-smi", metavar="PATH", help="path to npu-smi (default: search PATH)")
    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument("--color", action="store_true", help="force ANSI colors (useful for screenshots)")
    color_group.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    parser.add_argument("--lang", choices=("auto", "en", "zh"), default="auto", help="UI language (default: auto)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def supports_color() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return sys.stdout.isatty()


def configure_redirected_stdout() -> None:
    if os.name != "nt" or sys.stdout.isatty():
        return
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(encoding="utf-8")
    except Exception:
        pass


def terminal_width() -> int:
    return max(64, min(140, shutil.get_terminal_size((100, 30)).columns))


def terminal_height() -> int:
    return max(8, min(200, shutil.get_terminal_size((100, 30)).lines))


def frame_payload(
    services: Sequence[ServiceSnapshot],
    npus: Sequence[NpuSnapshot],
    npu_error: str,
    averages: Optional[Dict[int, Tuple[float, float, float, int]]] = None,
    usage_window: float = 5.0,
) -> Dict[str, object]:
    def service_dict(item: ServiceSnapshot) -> Dict[str, object]:
        unavailable = set(item.unavailable)

        def optional(name: str, value: float, digits: int = 6) -> Optional[float]:
            return None if name in unavailable else round(value, digits)

        return {
            "name": item.name,
            "url": item.url,
            "online": item.online,
            "error": item.error,
            "model": item.model,
            "engine": item.engine,
            "max_seqs": item.max_seqs,
            "running": item.running,
            "waiting": item.waiting,
            "waiting_capacity": (
                item.waiting_capacity if item.waiting_reason_available else None
            ),
            "waiting_deferred": (
                item.waiting_deferred if item.waiting_reason_available else None
            ),
            "swapped": None if "swapped" in unavailable else item.swapped,
            "kv_cache_usage": optional("kv", item.kv, 4),
            "prompt_tokens_per_second": optional("prompt", item.prompt_tps, 3),
            "generation_tokens_per_second": optional("generation", item.gen_tps, 3),
            "requests_per_second": optional("success", item.req_tps, 4),
            "ttft_seconds": optional("ttft", item.ttft),
            "tpot_seconds": optional("tpot", item.tpot),
            "e2e_seconds": optional("e2e", item.e2e),
            "queue_seconds": optional("queue", item.queue),
            "prefill_seconds": optional("prefill", item.prefill),
            "decode_seconds": optional("decode", item.decode),
            "itl_seconds": optional("itl", item.itl),
            "preemptions": None if "preempt" in unavailable else item.preempt,
            "spec_decode_accept_percent": optional("spec", item.mtp, 2),
            "success_total": None if "success" in unavailable else item.success_total,
            "prompt_tokens_total": None if "prompt" in unavailable else item.prompt_total,
            "generation_tokens_total": (
                None if "generation" in unavailable else item.gen_total
            ),
            "cached_prompt_tokens_total": (
                None if "cached_prompt" in unavailable else item.cached_prompt_total
            ),
            "prefix_cache_hit_percent": optional(
                "prefix_cache", item.prefix_cache * 100.0, 2
            ),
            "unavailable_metrics": item.unavailable,
        }

    def npu_dict(item: NpuSnapshot) -> Dict[str, object]:
        average = averages.get(item.id) if averages else None
        return {
            "id": item.id,
            "name": item.name,
            "health": item.health,
            "aicore_percent": item.aicore,
            "aivector_percent": item.aivector,
            "hbm_bandwidth_percent": (
                None if item.hbm_bw is None else round(item.hbm_bw, 2)
            ),
            "aicore_avg_percent": (
                None if average is None else round(average[0], 2)
            ),
            "aivector_avg_percent": (
                None if average is None else round(average[1], 2)
            ),
            "hbm_bandwidth_avg_percent": (
                None if average is None else round(average[2], 2)
            ),
            "avg_sample_count": None if average is None else average[3],
            "hbm_used_mb": item.hbm_used,
            "hbm_total_mb": item.hbm_total,
            "hbm_percent": round(item.hbm_pct, 2),
            "temperature_c": item.temp,
            "power_w": item.power,
        }

    return {
        "tool": "npu-top",
        "version": __version__,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "usage_average_window_seconds": usage_window,
        "services": [service_dict(item) for item in services],
        "npus": [npu_dict(item) for item in npus],
        "npu_error": npu_error or None,
    }


def render_frame(
    services: Sequence[ServiceSnapshot],
    npus: Sequence[NpuSnapshot],
    npu_error: str,
    monitor: Monitor,
    t: Translator,
    theme: Theme,
    args: argparse.Namespace,
    interval: float,
    interactive: bool,
    max_lines: Optional[int] = None,
) -> str:
    width = terminal_width()
    usage_averages: Dict[int, Tuple[float, float, float, int]] = {}
    for npu in npus:
        average = monitor.npu_usage_average(npu.id)
        if average is not None:
            usage_averages[npu.id] = average
    header = [
        f"{theme.bold('npu-top')} {__version__}  {t('subtitle')}  "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "─" * width,
    ]
    if max_lines is None:
        lines = list(header)
        for service in services:
            lines.extend(render_service(service, t, theme, args.spark, width))
            if args.throughput_chart:
                chart = render_throughput_chart(
                    service.throughput_history, t, theme, width
                )
                if chart:
                    lines.append("")
                    lines.extend(chart)
            lines.append("")
        lines.extend(
            render_npus(
                npus,
                npu_error,
                monitor.npu_history,
                t,
                theme,
                args.spark,
                usage_averages,
                monitor.usage_window,
            )
        )
        if args.chart:
            chart = render_chart(npus, t, theme, width)
            if chart:
                lines.append("")
                lines.extend(chart)
        if interactive:
            lines.extend(["", theme.dim(t("quit_hint", interval=interval))])
        return "\n".join(lines)

    limit = max(8, max_lines)
    service_groups = [
        split_service_lines(
            service,
            render_service(service, t, theme, args.spark, width),
            args.spark,
        )
        for service in services
    ]
    core_lines: List[str] = []
    optional_lines: List[str] = []
    for block in service_groups:
        for index, group in enumerate(block):
            target = core_lines if index < 3 else optional_lines
            target.extend(group)

    full_npu = (
        render_npus(
            npus,
            npu_error,
            monitor.npu_history,
            t,
            theme,
            args.spark,
            usage_averages,
            monitor.usage_window,
        )
        if width >= 96
        else []
    )
    compact_npu = render_npus_compact(npus, npu_error, t, theme, width)
    summary_npu = render_npus_summary(npus, npu_error, t, theme, width)
    hint = theme.dim(t("quit_hint", interval=interval))

    natural = list(header) + core_lines + optional_lines
    if natural:
        natural.append("")
    natural.extend(full_npu or compact_npu)
    if len(natural) + 1 <= limit:
        natural.append(hint)
        lines = natural
    elif len(natural) <= limit:
        lines = natural
    else:
        lines = list(header) + core_lines
        fallback_spacer = bool(lines)
        for candidate in (full_npu, compact_npu, summary_npu):
            if not candidate:
                continue
            for spacer in (fallback_spacer, False):
                need = len(candidate) + (1 if spacer else 0)
                if len(lines) + need <= limit:
                    if spacer:
                        lines.append("")
                    lines.extend(candidate)
                    break
            else:
                continue
            break
        for line in optional_lines:
            if len(lines) >= limit:
                break
            lines.append(line)

    if args.throughput_chart:
        for service in services:
            chart = render_throughput_chart(
                service.throughput_history, t, theme, width
            )
            if chart and len(lines) + 1 + len(chart) <= limit:
                lines.append("")
                lines.extend(chart)
    if args.chart:
        chart = render_chart(npus, t, theme, width)
        if chart and len(lines) + 1 + len(chart) <= limit:
            lines.append("")
            lines.extend(chart)
    if len(lines) < limit:
        lines.append(hint)
    return "\n".join(lines[:limit])


def wait_for_key(seconds: float) -> bool:
    if os.name == "nt":
        import msvcrt

        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key.lower() == "q" or key == "\x03":
                    return True
            time.sleep(0.05)
        return False
    ready, _, _ = select.select([sys.stdin], [], [], seconds)
    if not ready:
        return False
    key = sys.stdin.read(1)
    return key.lower() == "q" or key == "\x03" or key == ""


def run_tui(
    monitor: Monitor,
    t: Translator,
    theme: Theme,
    args: argparse.Namespace,
    interval: float,
) -> int:
    restore = None
    if os.name != "nt":
        try:
            import termios
            import tty

            old = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            restore = (termios, old)
        except Exception:
            restore = None

    use_alt_screen = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    if use_alt_screen:
        sys.stdout.write("\033[?1049h")
    sys.stdout.write("\033[?25l")
    sys.stdout.flush()
    try:
        while True:
            services, npus, npu_error = monitor.poll()
            frame = render_frame(
                services,
                npus,
                npu_error,
                monitor,
                t,
                theme,
                args,
                interval,
                True,
                terminal_height(),
            )
            sys.stdout.write("\033[H\033[2J" + frame)
            sys.stdout.flush()
            if wait_for_key(interval):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if restore is not None:
            module, old = restore
            module.tcsetattr(sys.stdin.fileno(), module.TCSADRAIN, old)
        sys.stdout.write("\033[?25h")
        if use_alt_screen:
            sys.stdout.write("\033[?1049l")
        sys.stdout.write("\n")
        sys.stdout.flush()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_redirected_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config, bool(args.config))

    if args.discover:
        services = discover_services(api_key=resolve_api_key(args, config))
        payload = [
            {
                "pid": item.pid,
                "engine": item.engine,
                "model": item.model,
                "host": item.host,
                "port": item.port,
                "max_seqs": item.max_seqs,
                "url": f"http://{item.host}:{item.port}/metrics",
            }
            for item in services
        ]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    lang = resolve_lang(args.lang)
    t = Translator(lang)
    theme = Theme(enabled=args.color or (not args.no_color and supports_color()))

    try:
        endpoints = build_endpoints(args, config)
        interval = float(
            args.interval if args.interval is not None else config.get("interval", 1.0)
        )
        timeout = float(
            args.timeout if args.timeout is not None else config.get("timeout", 3.0)
        )
        rate_window = float(
            args.rate_window
            if args.rate_window is not None
            else config.get("rate_window", 10.0)
        )
        usage_window = float(
            args.usage_window
            if args.usage_window is not None
            else config.get("usage_window", 5.0)
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    interval = max(0.2, interval)
    if timeout <= 0:
        parser.error("--timeout must be > 0")
    if rate_window <= 0:
        parser.error("--rate-window must be > 0")
    if usage_window <= 0:
        parser.error("--usage-window must be > 0")

    npu_enabled = not args.no_npu and config.get("npu", True) is not False
    npu_binary = args.npu_smi or config.get("npu_smi") or shutil.which("npu-smi")
    auto_enabled = (
        not args.endpoint
        and not args.no_auto
        and (args.auto or bool(config.get("auto_discover", False)))
    )
    monitor = Monitor(
        endpoints,
        npu_binary=str(npu_binary) if npu_binary else None,
        timeout=timeout,
        npu_enabled=npu_enabled,
        rate_window=max(0.2, min(rate_window, 300.0)),
        usage_window=max(0.5, min(usage_window, 300.0)),
        usage_extra_enabled=not args.no_usage_extra,
        auto_discover=auto_enabled,
    )

    def one_shot() -> Tuple[List[ServiceSnapshot], List[NpuSnapshot], str]:
        services, npus, npu_error = monitor.poll(ensure_extras=True)
        if not args.no_warmup:
            if args.warmup is not None:
                warmup = args.warmup
            elif any(service.engine == "orinfer" for service in services):
                # Orinfer updates token counters when a request completes, so a
                # three-second sample often lands between two completions.
                warmup = 20.0
            else:
                warmup = 3.0
            time.sleep(max(0.2, min(warmup, 30.0)))
            services, npus, npu_error = monitor.poll()
        return services, npus, npu_error

    if args.json:
        services, npus, npu_error = one_shot()
        averages: Dict[int, Tuple[float, float, float, int]] = {}
        for npu in npus:
            average = monitor.npu_usage_average(npu.id)
            if average is not None:
                averages[npu.id] = average
        print(
            json.dumps(
                frame_payload(
                    services,
                    npus,
                    npu_error,
                    averages,
                    monitor.usage_window,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.once or not (sys.stdout.isatty() and sys.stdin.isatty()):
        services, npus, npu_error = one_shot()
        print(render_frame(services, npus, npu_error, monitor, t, theme, args, interval, False))
        return 0

    return run_tui(monitor, t, theme, args, interval)


if __name__ == "__main__":
    raise SystemExit(main())
