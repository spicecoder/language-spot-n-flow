# Spot [Grab], Scene & Flow — Pulse-Bounded Transformers & KV-Cache Eviction

**Research code, repeatable A/B benchmarks, Hugging Face Instruct Adapter Compiler, OpenAI/Ollama-compatible serving runtime, and Blind Psycholinguistic Lab from [IntentixLab](https://intentixlab.com/spot-and-flow/index.html).**

- **Empirical Findings Report:** [Pulse-Bounded Transformers: Empirical Findings Across GPT-2 & Qwen2.5 (RoPE + GQA)](https://intentixlab.com/spot-and-flow/pulse-bounded-transformers-empirical-findings.html)
- **Live Instruct Adapter (Hugging Face Hub):** [`ppronab/Qwen2.5-1.5B-Instruct-SpotFlow-Balanced`](https://huggingface.co/ppronab/Qwen2.5-1.5B-Instruct-SpotFlow-Balanced)
- **Self-Hosting & Deployment Guide:** [`spot_flow_bench/SERVICE_GUIDE.md`](spot_flow_bench/SERVICE_GUIDE.md)
- **Agentic Platform:** [IntentionSpace Studio](https://intentionspace.org)

---

## Core Idea

Instead of treating language as an unbounded lower-triangular token chain (`O(N^2)` attention, linear `O(T)` KV-cache growth), **Spot-n-Flow** enforces biologically inspired cognitive pulse boundaries directly inside Transformer self-attention and KV-cache management:

1. **Spot [Grab] (`r_t → 1`)** — Static entities, subjects, and spatial anchors locked into working memory (typically 2–4 per pulse).
2. **Flow (`r_t → 0`)** — Directional verbs, prepositions, and causal/state transitions acting across Grabs.
3. **Stop [Reset] (`[STOP]`)** — A learned `SpotFlowCompressionGate` compresses the completed pulse into a single invariant vector and **physically evicts** raw historical Key/Value vectors from GPU memory (verified to `1.19e-07`–`4.77e-07` numerical equivalence with parallel `M_pulse` training).

---

## Headline Empirical Results

| Stage & Backbone | Corpus | Trainable Params | Attention Pruned | Physical KV-Cache Savings | Router BalAcc (`GRAB / FLOW` F1) | Key Finding |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Stage 1A:** 30M GPT-2 (Scratch) | Tiny Shakespeare | 100% (31.8M) | **85.88%** | **83.9%** (`33.3` vs `172.3` peak) | **96.2%** (`97.8 / 92.3`) | **Beat dense Causal** (`110.89` vs `113.89` PPL) & Anchor Recall (`83.8` vs `84.9`) |
| **Stage 1B:** 30M GPT-2 (Scratch) | Bertrand Russell (3 Books) | 100% (30.0M) | **86.15%** | **85.0%** (`28.7` vs `174.3` peak) | **97.5%** (`98.2 / 96.3`) | **`M_pulse` beat dense Causal** (`107.33` vs `111.57` PPL) & eliminated loops |
| **Stage 1C:** Pretrained GPT-2 124M | Tiny Shakespeare | 100% (138.6M) | **86.06%** | **84.8%** (`29.3` vs `172.3` peak) | **96.3%** (`97.6 / 91.5`) | Residual gate + annealing beat `M_pulse` (`37.93` vs `39.49` PPL; Anchor `24.3` vs `27.0`) |
| **Stage 2:** Frozen `Qwen2.5-0.5B` (RoPE + 7:1 GQA) | Bertrand Russell (3 Books) | **1.87%** (9.39M) | **76.66%** (`W=1`) / **86.19%** (`W=0`) | **71.5%** (`W=1`) / **84.3%** (`W=0`) on top of GQA | **94.2%** (`96.2 / 92.0`) | `19.63` PPL (`W=1`) vs `15.16` causal; **100% zero-shot 3-stage exfiltration detection** |
| **HF Instruct Release:** Frozen `Qwen2.5-1.5B-Instruct` (6:1 GQA) | Multi-Domain Chat + KL Self-Distillation | **1.20%** (18.79M) | `W=1` Balanced | **49.2%** *(short turn)* to **70%+** *(multi-turn)* on top of GQA | **83.6%** | Live on [Hugging Face Hub](https://huggingface.co/ppronab/Qwen2.5-1.5B-Instruct-SpotFlow-Balanced); **2/2 zero-shot exfiltration detection** |

---

## Quickstart 1 — Serve the Live Hugging Face Adapter (OpenAI & Ollama Compatible)

```bash
git clone https://github.com/spicecoder/language-spot-n-flow.git
cd language-spot-n-flow
pip install -r spot_flow_bench/requirements.txt

# Downloads the 80 MB adapter directly from Hugging Face Hub and launches the live console + APIs
python -m spot_flow_bench.spotflow_serve \
  --adapter hf://ppronab/Qwen2.5-1.5B-Instruct-SpotFlow-Balanced \
  --host 0.0.0.0 \
  --port 11435 \
  --device cuda \
  --block-restricted
```

- **Live Telemetry Console & Playground:** `http://localhost:11435/`
- **OpenAI Chat Endpoint:** `POST http://localhost:11435/v1/chat/completions`
- **Ollama Chat Endpoint:** `POST http://localhost:11435/api/chat`
- **Zero-Generation Trajectory Guardrail API:** `POST http://localhost:11435/v1/spotflow/analyze`

---

## Quickstart 2 — Compile Any Hugging Face RoPE + GQA Instruct Model

No custom domain dataset required. Point to any supported Hugging Face Instruct model (`Qwen2.5`, `Llama-3`, `Mistral`, `SmolLM`, `DeepSeek-R1-Distill`) and choose a compression profile (`ultra-fidelity` = `W=2`, `balanced` = `W=1`, `max-compression` = `W=0`):

```bash
python -m spot_flow_bench.spotflow_compile \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --profile balanced \
  --device cuda
```

See [`spot_flow_bench/SERVICE_GUIDE.md`](spot_flow_bench/SERVICE_GUIDE.md) for cloud deployment (Vultr + Caddy HTTPS) and one-command Hugging Face Hub publishing (`spotflow_hub.py`).

---

## Quickstart 3 — Reproduce the Stage 1 & Stage 2 A/B Benchmarks

```bash
# Stage 1: GPT-2 A/B benchmark (causal vs m_pulse vs spot_flow)
python -m spot_flow_bench.run_experiment --dataset shakespeare --steps 1000 --device cuda
python -m spot_flow_bench.run_experiment --dataset russell_collection --steps 1000 --device cuda

# Stage 2: Modern RoPE + GQA frozen-base adapter benchmark (Qwen2.5-0.5B)
python -m spot_flow_bench.run_modern_experiment \
  --model Qwen/Qwen2.5-0.5B \
  --dataset russell_collection \
  --steps 600 \
  --save-adapters \
  --device cuda
```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `spot_flow_bench/modern_adapter.py` | Frozen-base RoPE + GQA `ModernSpotFlowWrapper`, low-rank residual `SpotFlowCompressionGate`, zero-VRAM KL self-distillation, and exact physical KV-cache eviction |
| `spot_flow_bench/spotflow_compile.py` | Model-name-only Hugging Face Instruct Adapter Compiler (`ultra-fidelity`, `balanced`, `max-compression`) |
| `spot_flow_bench/spotflow_serve.py` | Zero-extra-dependency OpenAI/Ollama/IntentionSpace serving runtime + built-in web console |
| `spot_flow_bench/spotflow_hub.py` | Hugging Face Hub publisher (auto-generated Model Cards with `base_model:` Model Tree linking) & `hf://` loader |
| `spot_flow_bench/run_experiment.py` & `models.py` | Stage 1 GPT-2 scratch & pretrained 124M A/B benchmark suite |
| `spot_flow_bench/run_modern_experiment.py` | Stage 2 `Qwen2.5` Pareto frontier & Zero-Shot Restricted-Flow security probe |
| `spot_flow_bench/results/` | Saved benchmark plots, `summary.json`, and `report.md` files for every published run |
| `spot-flow-lab/` | ReactJS + Vite Two-Stage Blind Human Cognitive Segmentation Lab (supports local/LAN Ollama & OpenAI) |
| `dn_crossbar_simulator*.py` & `Hardware-AgnosticCognitiveCompilation.md` | Post-GPU analog memristor crossbar compilation notes & simulators |

---

## Blind Human Psycholinguistic Lab (`spot-flow-lab/`)

```bash
cd spot-flow-lab
npm install
npm run dev
```

Open the local URL shown in your terminal to run the Two-Stage Blind Human Tagging vs. AI Baseline alignment protocol and export trial metrics to CSV or JSON.

---

## Citation

```bibtex
@techreport{pal2026spotflow,
  title       = {Spot [Grab], Scene and Flow: Pulse-Bounded Attention and Physical KV-Cache Eviction for Modern Transformers},
  author      = {Pal, Pronab},
  institution = {IntentixLab},
  year        = {2026},
  url         = {https://intentixlab.com/spot-and-flow/pulse-bounded-transformers-empirical-findings.html}
}
```
