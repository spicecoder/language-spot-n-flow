# Spot-n-Flow Compiler & Self-Hosted LLM Service

**Turn any supported open-weight HuggingFace Instruct model into a Pulse-Bounded, KV-Cache-Evicting, IntentionSpace-ready LLM service — with zero custom dataset required.**

---

## What You Get

1. **Model-Name-Only Adapter Compilation (`spotflow_compile.py`)**
   - Point to any supported HuggingFace RoPE + GQA Instruct model (`Qwen2.5-Instruct`, `Llama-3/3.1/3.2-Instruct`, `Mistral-Instruct`, `SmolLM`, `DeepSeek-R1-Distill`).
   - Base weights stay **100% frozen** (`bf16`). Zero-VRAM Frozen-Base KL Self-Distillation preserves instruction following and JSON structure while training a portable **~20–150 MB `.pt` adapter** (`~1.8%` params).
   - No domain dataset needed — the compiler ships with a built-in general, coding, enterprise-ops, security, and **IntentionSpace Scenario-to-Workflow** calibration corpus.

2. **Three User-Facing Compression Profiles**

   | Profile | Internal Window | Typical KV Savings (on top of GQA) | Recommended For |
   |---|---|---|---|
   | `ultra-fidelity` | `W = 2` | ~55–60% | Complex code, legal, multi-step math |
   | `balanced` *(Default)* | `W = 1` | ~70–75% | General chat, RAG, **IntentionSpace Studio** |
   | `max-compression` | `W = 0` | ~82–85% | Edge GPUs & maximum concurrent sessions |

   The chosen profile is embedded directly inside the compiled `.pt` file—users never need to pass matching flags at serve time.

3. **Drop-In Serving Runtime (`spotflow_serve.py`)**
   - `GET /` — Built-in **Service Front Page**, Live Playground, IntentionSpace Studio Scenario Tester, and API Quickstart.
   - `POST /v1/chat/completions` & `GET /v1/models` — **OpenAI-compatible** API with live `spotflow_telemetry` and `X-SpotFlow-*` headers.
   - `POST /api/chat` & `GET /api/tags` — **Ollama-compatible** API.
   - `POST /v1/intentionspace/parse` — **IntentionSpace.org Studio API**: parses a natural-language scenario into `[GRAB]`/`[FLOW]` pulses, runs Restricted-Flow security verification, and returns an executable **Agentic Workflow JSON**.
   - `POST /v1/spotflow/analyze` — Millisecond standalone Grab/Flow & Multi-Sentence Restricted-Flow security audit (can run alongside any external LLM such as OpenAI, Claude, Gemini, or Ollama).

---

## 3-Step Self-Hosting Guide (Local RTX GPU or Vultr Cloud GPU)

### Step 1 — Install
```bash
git clone https://github.com/spicecoder/language-spot-n-flow.git
cd language-spot-n-flow
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / Vultr:      source .venv/bin/activate
pip install -r spot_flow_bench/requirements.txt
```

### Step 2 — Compile Your HuggingFace Instruct Model
No dataset required. Pick your model and profile (`ultra-fidelity`, `balanced`, or `max-compression`):

```bash
python -m spot_flow_bench.spotflow_compile \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --profile balanced \
  --device cuda
```

> **VRAM guide:**
> - `Qwen/Qwen2.5-1.5B-Instruct` — fits easily on **8 GB+ GPU** (compiles in ~3–5 minutes on RTX GPU).
> - `Qwen/Qwen2.5-3B-Instruct` — fits on **12–16 GB GPU**.
> - `Qwen/Qwen2.5-7B-Instruct` / `meta-llama/Llama-3.1-8B-Instruct` — fits on **24 GB GPU** (e.g., Vultr L4 / A10G / RTX 4090).
> - *(Optional)* Pass `--extra-corpus path/to/domain.txt` to blend proprietary terminology into the calibration pack.

The compiler automatically runs post-compile QA (Chat KV savings, IntentionSpace JSON validity, and 3-stage Restricted-Flow security probe) and writes:
- `spot_flow_bench/adapters/Qwen_Qwen2.5-1.5B-Instruct__balanced.pt`
- `spot_flow_bench/adapters/Qwen_Qwen2.5-1.5B-Instruct__balanced.qa.json`

### Step 3 — Launch Your Service
```bash
python -m spot_flow_bench.spotflow_serve \
  --adapter auto \
  --host 0.0.0.0 \
  --port 11435 \
  --device cuda \
  --block-restricted
```

Open **`http://<your-server-ip>:11435/`** in any browser to use the interactive console and copy pre-filled API snippets.

---

## Deploying Publicly for `intentionspace.org` Studio (Vultr / Cloud GPU)

When exposing the runtime on the public internet (for example, `https://llm.intentionspace.org`), enable Bearer token auth and terminate TLS with Caddy or Nginx:

1. **Start `spotflow_serve` bound to localhost with an API key:**
   ```bash
   export SPOTFLOW_API_KEY="sf_live_replace_with_strong_secret"
   python -m spot_flow_bench.spotflow_serve \
     --adapter auto \
     --host 127.0.0.1 \
     --port 11435 \
     --device cuda \
     --block-restricted
   ```

2. **Add automatic HTTPS with Caddy (`/etc/caddy/Caddyfile`):**
   ```caddy
   llm.intentionspace.org {
       reverse_proxy 127.0.0.1:11435
   }
   ```

3. **Call from `intentionspace.org` Studio to Parse a Scenario & Trigger Agentic Workflows:**
   ```javascript
   const res = await fetch("https://llm.intentionspace.org/v1/intentionspace/parse", {
     method: "POST",
     headers: {
       "Content-Type": "application/json",
       "Authorization": "Bearer sf_live_replace_with_strong_secret"
     },
     body: JSON.stringify({
       scenario: "When a customer submits a damaged-item return photo, verify the order number in Shopify, inspect the photo for visible damage, issue a replacement shipment if approved, and email the tracking link."
     })
   });

   const data = await res.json();
   // data.blocked      -> true if Multi-Sentence Restricted Flow exfiltration detected
   // data.workflow     -> { scenario_title, spots_grabs, flows, agentic_steps, guardrails }
   // data.audit        -> token-level GRAB / FLOW / STOP pulse map
   // data.telemetry    -> { kv_savings_pct, peak_kv_kb, stop_resets, tok_per_sec }
   ```

4. **Drop-In OpenAI Python SDK Usage:**
   ```python
   from openai import OpenAI

   client = OpenAI(
       base_url="https://llm.intentionspace.org/v1",
       api_key="sf_live_replace_with_strong_secret",
   )
   resp = client.chat.completions.create(
       model="Qwen/Qwen2.5-1.5B-Instruct+balanced(W=1)",
       messages=[{"role": "user", "content": "Summarize why KV-cache eviction scales concurrent LLM serving."}],
   )
   print(resp.choices[0].message.content)
   ```

---

## Publishing & Sharing Adapters on Hugging Face Hub (Model Tree Visibility)

Publishing a compiled `.pt` adapter to Hugging Face automatically links it into the official base model's **Model Tree** (via `base_model:` YAML metadata) and attaches an auto-generated Model Card with your live QA metrics and paper link.

### Publish an Already-Compiled Adapter (No Retraining Needed)
```bash
# One-time login (or set HF_TOKEN env var)
huggingface-cli login

python -m spot_flow_bench.spotflow_hub publish \
  --adapter spot_flow_bench/adapters/Qwen_Qwen2.5-1.5B-Instruct__balanced.pt \
  --repo-id intentixlab/Qwen2.5-1.5B-Instruct-SpotFlow-Balanced
```
*(Optional: add `--zenodo-doi 10.5281/zenodo.xxxxxxx` or `--arxiv-id 2612.xxxxx`.)*

### Or Compile & Publish in One Command
```bash
python -m spot_flow_bench.spotflow_compile \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --profile balanced \
  --device cuda \
  --push-to-hub intentixlab/Qwen2.5-1.5B-Instruct-SpotFlow-Balanced
```

### Serve Any Published Adapter Directly from Hugging Face Hub
Any developer worldwide can now launch your published adapter in one line:
```bash
python -m spot_flow_bench.spotflow_serve \
  --adapter hf://intentixlab/Qwen2.5-1.5B-Instruct-SpotFlow-Balanced \
  --host 0.0.0.0 \
  --port 11435 \
  --device cuda \
  --block-restricted
```

