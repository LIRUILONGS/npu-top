# npu-top

[![ci](https://github.com/LIRUILONGS/npu-top/actions/workflows/ci.yml/badge.svg)](https://github.com/LIRUILONGS/npu-top/actions/workflows/ci.yml)

简体中文 | [English](https://github.com/LIRUILONGS/npu-top/blob/main/README.en.md)

单文件、零第三方依赖的 **vLLM / Orinfer + 昇腾 NPU** 终端监控工具。

`npu-top` 只有一个 Python 文件，不依赖任何第三方运行时包。它只读地读取两个来源：
vLLM 或 Orinfer 的 Prometheus 指标接口，以及昇腾的 `npu-smi info`。一个终端界面同时展示
推理服务质量与 NPU 硬件状态。

![npu-top 终端界面](https://raw.githubusercontent.com/LIRUILONGS/npu-top/main/docs/screenshots/overview.png)

*实际运行采样：DeepSeek V4 Flash + 8 × 昇腾 910B2。*

> 状态：alpha。CLI 和 JSON 字段已经可用，但 1.0 之前可能调整。

## 为什么还需要一个监控工具

现有的 vLLM 面板很擅长展示服务指标，但硬件视图通常围绕 NVIDIA 的 NVML/DCGM
构建。昇腾服务器使用的是另一套接口，这些面板要么显示为空，要么不支持。`npu-top`
保留这些工具好用的部分，同时把昇腾作为一等公民：

- 自动识别 Prometheus 端点是 vLLM 还是 Orinfer，不需要改配置。
- 一屏看全服务吞吐、KV Cache（vLLM）、排队时间、TTFT、E2E、抢占和投机解码接受率。
- Orinfer 额外展示前缀缓存命中率；它未导出的 KV、抢占、MTP、TPOT、ITL 明确显示为不可用。
- 通过 `npu-smi` 读取每张卡的 AICore、HBM、温度、功耗，并给出汇总行。
- 同一个命令同时支持实时 TUI、单次文本输出和 JSON 输出。
- 零运行时依赖，不上报遥测，不写状态文件。

相关项目（指标布局参考了它们）：

- [`Gamattention/llm-top`](https://github.com/Gamattention/llm-top)：精简的 vLLM TUI。
- [`InfraWhisperer/llmtop`](https://github.com/InfraWhisperer/llmtop)：多后端、单二进制监控。
- [`tomaskir/vllm-monitor`](https://github.com/tomaskir/vllm-monitor)：完整的 vLLM 排队、抢占和投机解码指标。

这些工具在 NVIDIA 环境中很成熟。`npu-top` 保留同样的服务指标设计，并补上昇腾硬件视图。

## 功能

- 实时终端界面，按 `q` 退出。
- 终端高度不足时自动折叠 NPU 明细，优先保留并发、排队和输入/输出吞吐，关键指标不会被顶出屏幕。
- 一个界面同时监控多个 vLLM / Orinfer 端点。
- 自动发现本机正在运行的 vLLM / Orinfer 服务（支持带 Bearer Token 的 `/metrics`），不再需要按机器改端口或模型名。
- 滚动窗口速率，而不只是累计值：输入/生成 token 每秒、请求每秒；抢占数按本区间统计。
- 可选的输入/生成吞吐柱状图，带峰值、平均值和独立量程。
- 基于 histogram 的 TTFT、E2E、排队、prefill、decode；vLLM 还支持 TPOT 和 ITL。
- 可选趋势曲线，以及可选的 8 卡分组柱状图。
- `--once` 适合日志，`--json` 适合脚本和看板。
- 中英文界面、自动颜色检测、支持 `NO_COLOR`；`--color` 可强制颜色，适合截图。
- API Key 支持环境变量、dotenv 文件和临时参数，不会打印到终端。
- wheel 约 22 KB，源码就是一个 `npu_top.py`。

## 安装

要求：Python 3.9+；采集 NPU 需要 Linux，并且 `npu-smi` 在 `PATH` 中。

```bash
# 从 PyPI 安装（安装后的命令仍然是 npu-top）
pip install vllm-npu-top

# 或者从源码安装
git clone https://github.com/LIRUILONGS/npu-top.git
cd npu-top
python3 -m pip install --user .

# 或者
pipx install .
```

也可以不安装，直接运行：

```bash
python3 npu_top.py --help
```

## 快速开始

```bash
# 默认：http://127.0.0.1:8000/metrics + npu-smi info（Orinfer/vLLM 均可）
npu-top

# 自动发现本机 vLLM / Orinfer 服务（无鉴权或配置了 api_key_env / api_key_file 时）
npu-top --auto

# 只列出发现结果，排障用
npu-top --discover

# Orinfer：8000 端口，32 路并发上限
npu-top -e ds41=http://127.0.0.1:8000 --max-seqs 32 --spark --throughput-chart

# vLLM：8900 端口，并显示 max-num-seqs
npu-top -e deepseek=http://127.0.0.1:8900 --max-seqs 32 --spark --throughput-chart

# 输出一帧到日志（vLLM 默认等 3 秒；Orinfer 识别后自动等 20 秒）
npu-top --once

# 长 prefill 或低流量时，把采样窗口拉长到 5 秒
npu-top --once --warmup 15

# Orinfer 的计数按请求完成跳变；用 30 秒滚动窗口更稳定
npu-top --once --warmup 15 --rate-window 30

# 不采第二次样，立即输出
npu-top --once --no-warmup

# JSON 输出
npu-top --json

# 可选的 NPU 分组柱状图
npu-top --chart --spark

# 非昇腾机器上关闭 NPU 采集
npu-top --no-npu --once
```

### 自动发现

`npu-top --auto` 会扫描本机 `/proc` 中的 vLLM / Orinfer serve 进程，探测其
`/metrics` 端点并自动生成监控列表；配置文件里也可以设置 `"auto_discover": true`
让每次启动自动发现。命令行显式 `-e/--endpoint` 时，自动发现不会覆盖手工端点。

如果 `/metrics` 需要鉴权，先通过 `--api-key`、`NPU_TOP_API_KEY`，或在配置中设置
`api_key_env` / `api_key_file` 提供 Token；否则探测会得到 401，`--discover` 会显示空列表。

```bash
# 临时指定 Token 并查看发现结果
NPU_TOP_API_KEY='...' npu-top --discover

# 直接启动自动发现的 TUI
NPU_TOP_API_KEY='...' npu-top --auto --spark --throughput-chart --lang zh
```

### 常用组合

参数可以自由组合，顺序无关。

```bash
# 中文 + 趋势 + 吞吐柱状图 + NPU 柱状图
npu-top --lang zh --spark --throughput-chart --chart

# 输出一帧，适合日志或截图
npu-top --once --lang zh --spark --chart --no-color

# JSON 输出
npu-top --json --lang zh

# 指定端点 + 并发上限 + 趋势 + 吞吐柱状图
npu-top -e deepseek=http://127.0.0.1:8900 --max-seqs 32 --spark --throughput-chart --lang zh
```

`--once` 和 `--json` 同时使用时输出 JSON；JSON 模式下 `--spark` 和 `--chart`
不生效。要进入实时 TUI，不要加 `--once` 或 `--json`。

`--throughput-chart` 在 TUI 中展示最近 30 个采样点的输入/生成吞吐柱状图。
它需要连续采样，`--once` 只有两次采样，图形意义有限；长期历史请使用
Prometheus + Grafana。

TUI 中按 `q` 退出，`Ctrl-C` 也可以停止。

## 示例输出

`--chart` 会在服务指标下方增加 8 卡分组柱状图：

![npu-top 柱状图](https://raw.githubusercontent.com/LIRUILONGS/npu-top/main/docs/screenshots/chart.png)

`--no-color` 适合日志、截图和邮件：

![npu-top 单色输出](https://raw.githubusercontent.com/LIRUILONGS/npu-top/main/docs/screenshots/nocolor.png)

以下文本数值仅作示例（截图来自真实采样）：

```text
npu-top 0.3.3  vLLM / Orinfer + 昇腾 NPU  2026-12-16 11:30:00
────────────────────────────────────────────────────────
deepseek  DeepSeek-V4-Flash  vllm  http://127.0.0.1:8900/metrics
  并发  ████░░░░░░░░░░░░ 7/32   排队 0   KV缓存 █░░░░░░░░░░░   7.2%
  吞吐  输入      0.0 tok/s   生成    191.7 tok/s   请求  0.00/s
  延迟  TTFT   2.04s  TPOT    39ms  E2E  68.44s  队列     0ms
  投机解码 接受  95.7%   抢占 0   成功 6.5K   累计 入 138.62M / 出 4.53M

NPU 算力 / 显存 / 温度 / 功耗
  NPU0  910B2  OK     算力 ███░░░░░░░  32%  显存 ███████████░ 93.6% ( 59.9/ 64.0G)  42C 180.0W
  累计  平均算力  32%   显存  93.6% (479.3/512.0G)   最高温度 42C   总功耗 1440W
```

## vLLM 与 Orinfer 适配

`npu-top` 根据 Prometheus 指标名前缀自动识别引擎，不需要额外参数：

- `vllm:*`：按 vLLM 指标解析。
- `orinfer_*`：按 Orinfer 指标解析。

Orinfer 的真实采样示例：

```text
ds41  deepseek-v4.1  orinfer  http://127.0.0.1:8000/metrics
  并发  ██████░░░░░░░░░░ 11/32   排队 0   KV缓存 不可用
  吞吐  输入      0.0 tok/s   生成      0.0 tok/s   请求  0.00/s
  延迟  TTFT  11.55s  TPOT     不可用  E2E  41.10s  队列   3.64s
  投机解码 接受    不可用   抢占 不可用   成功 222   累计 入 3.26M / 出 126.2K
  前缀缓存  58.1%
```

Orinfer 当前不导出 KV Cache 使用率、抢占次数、MTP draft/accept、TPOT 和 ITL，因此这些
字段显示为 `不可用`，JSON 中为 `null`，不会用 0 冒充。请求速率来自
`orinfer_request_latency_seconds_count` 的滚动窗口增量；前缀缓存命中率来自
`orinfer_cached_prompt_tokens_total / orinfer_prompt_tokens_total`。Orinfer 没有独立的
success counter，界面中的“成功”表示 latency histogram 的已完成请求数。
Orinfer 的 token 计数按请求完成更新，长请求期间短窗口可能显示 0；可用
`--rate-window 30` 或 `--rate-window 60` 查看滚动吞吐。

## API Key

命令行传入的端点使用 `NPU_TOP_API_KEY`：

```bash
export NPU_TOP_API_KEY='...'
npu-top -e deepseek=http://127.0.0.1:8900
```

配置文件中的每个端点可以用 `api_key_env` 指定自己的环境变量，避免把密钥写进 JSON。
也可以把 Token 放进权限为 600 的文件，用 `api_key_file` 指定：

```json
{
  "api_key_file": "/etc/vllm-metrics.env",
  "api_key_env": "VLLM_API_KEY"
}
```

`api_key_file` 支持两种格式：纯 Token 文件，或 `KEY=VALUE` 的 dotenv 文件；同时写
`api_key_env` 时会从 dotenv 中查找对应变量。`--api-key` 只用于临时测试，但它可能
出现在进程列表中，建议优先使用 `api_key_env` / `api_key_file`。

## 配置文件

如果存在 `~/.config/npu-top/config.json`（或
`$XDG_CONFIG_HOME/npu-top/config.json`），`npu-top` 会自动读取。也可以用
`--config PATH` 指定其他文件。命令行参数优先于配置。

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

说明：

- `url` 可以是基础地址（`http://host:8000`），也可以是完整的 metrics 地址。
- `--endpoint` 会替换配置中的 `endpoints` 列表，不会追加。
- `auto_discover` 为 `true` 时优先使用本机自动发现结果；发现不到时回退到 `endpoints`。
- `max_seqs` 只用于并发进度条，不会修改 vLLM。
- `npu` 设为 `false` 可以关闭硬件采集。
- `npu_smi` 可以指向非标准路径的 `npu-smi`。
- `api_key_env` / `api_key_file` 可以写在顶层（全局）或每个 endpoint 内（优先）。

示例文件见 [`examples/npu-top.json`](https://github.com/LIRUILONGS/npu-top/blob/main/examples/npu-top.json)。

## JSON 输出

```bash
npu-top --json | jq
```

字段保持扁平，方便脚本直接消费：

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

`kv_cache_usage` 是 0 到 1 的比例。吞吐字段是每秒值；单次 `--json` 默认对 vLLM 等 3 秒、
对 Orinfer 自动等 20 秒再采第二次样，长 prefill 场景可用 `--warmup 30`。速率使用
`--rate-window`（默认 10 秒）的滚动窗口，Orinfer 计数按请求完成跳变，建议
`--rate-window 30` 或 `60`。只需要瞬时 gauges 和累计值时可以加 `--no-warmup`。引擎不导出的指标统一为 `null`，
同时出现在 `unavailable_metrics` 中；例如 Orinfer 的 `kv_cache_usage`、`preemptions`、
`spec_decode_accept_percent`、`tpot_seconds` 和 `itl_seconds`。

## 昇腾 NPU 支持

`npu-top` 解析 `npu-smi info` 的表格输出，目前按昇腾 910B2 服务器的格式编写，
并兼容功耗/温度缺失的情况。如果你的 `npu-smi` 输出格式不同，欢迎带脱敏后的
fixture 提 issue 或 PR。

正常情况下读取 `npu-smi info` 不需要 root。如果系统要求提权，建议只给相关设备
文件增加读权限，不要用 root 长期运行监控面板。

## 范围

这个项目刻意保持很小，不包含：

- NVIDIA NVML/DCGM 采集（NVIDIA 环境请使用对应的原生面板）。
- 多节点聚合或 Kubernetes 服务发现。
- 内置 Prometheus 服务、告警或长期存储。
- 对 vLLM / Orinfer 或 NPU 设备的写操作。

这些适合做成独立项目。这里的目标是：在昇腾机器上提供一个足够小、足够可靠的统一视图。

## 开发

```bash
python3 -m py_compile npu_top.py
python3 -m unittest discover -s tests -v
```

测试覆盖 vLLM/Orinfer Prometheus 解析、区间速率、缺失指标的 `null` 语义、
`npu-smi` 解析、配置合并、HTTP 拉取和 JSON 序列化，全部使用标准库。

发布到 PyPI 的流程见 [RELEASING.md](https://github.com/LIRUILONGS/npu-top/blob/main/RELEASING.md)。

## 许可证

MIT，见 [LICENSE](https://github.com/LIRUILONGS/npu-top/blob/main/LICENSE)。
