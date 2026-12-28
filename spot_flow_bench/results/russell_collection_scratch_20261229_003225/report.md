# Spot [Grab] & Flow vs. Standard Causal GPT-2 — Benchmark Report

- **Dataset:** `russell_collection` (`8,499` units, `270,021` GPT-2 BPE tokens, `18,239` pulses)
- **Parser Mode:** `heuristic` | **Mean Grabs/Pulse:** `3.11` (`100.0%` within <= 4 Grabs ceiling) | **Mean Tokens/Pulse:** `14.8`
- **Model Init:** `scratch` (`n_layer=4`, `n_head=4`, `n_embd=192`, `block_size=128`, `steps=1000`) | **Retrofit Controls:** `residual_gate=False`, `mask_anneal_steps=0`, `gate_lr_mult=1.0x`
- **Attention Sparsity (`M_pulse` on Val Split):** **`80.2%`** of standard causal attention pairs pruned (`19.8%` active)
- **Parallel vs. Physical KV-Eviction Equivalence Self-Test:** PASS (`max_abs_diff = 1.19e-07`)

## 1. Quantitative Comparison Across Arms

| Arm | Params | Val Content PPL | Cross-Pulse Anchor PPL (Top-10%) | Router BalAcc (GRAB/FLOW F1) | Mean KV | Peak KV | KV Savings | Distinct-2 | Gen Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spot_flow` | 11,751,172 | 147.26 | 100.2 (57.8%) | 52.4% (79.7/17.2) | 9.6 | 21.0 | — | 0.936 | 289.2 tok/s |

## 2. Diagnostic Figures

![Loss & Perplexity Curves](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_collection_scratch_20261229_003225\loss_curves.png)

![KV-Cache Reset Trace](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_collection_scratch_20261229_003225\kv_cache_trace.png)

![Causal vs M_pulse Attention Mask](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_collection_scratch_20261229_003225\attention_mask_comparison.png)

## 3. Side-by-Side Generation Comparison (Identical Prompts & Seeds)

### Prompt 1: `Metaphysics, or the attempt to conceive the world as a whole`

**`spot_flow`** *(mean KV=9.73, peak KV=22, stops=6, distinct-2=0.932)*:
```text
Metaphysics, or the attempt to conceive the world as a whole of [STOP]  some other, that they have become different than so on a person that they are called [STOP]  a general number of the physical world. [STOP] 
It must be a priori phenomena than what is a certain. [STOP] 
Let us suppose that there is a given to see [STOP]  the thing will be the past. [STOP] 
The case, however, as a particular is only to the actual world.
```

### Prompt 2: `The law of causality, I believe, is a relic of a bygone age,`

**`spot_flow`** *(mean KV=9.24, peak KV=19, stops=8, distinct-2=0.958)*:
```text
The law of causality, I believe, is a relic of a bygone age, of [STOP]  the case, and the theory of an present definition of [STOP]  but not a thing, which is a mere body. [STOP] 
"What is so long as a given man-the matter of [STOP]  "mental" is not true. [STOP] 
We are said to consider any other time, [STOP]  but the actual space. [STOP] 
We can be regarded as we should have to be [STOP]  therefore this
```

### Prompt 3: `Knowledge by acquaintance differs from knowledge by description in that`

**`spot_flow`** *(mean KV=9.76, peak KV=22, stops=7, distinct-2=0.917)*:
```text
Knowledge by acquaintance differs from knowledge by description in that they are in [STOP]  the most that it is. [STOP] 
Thus, for the second time is [STOP]  for the object of a certain table, and [STOP]  but some are such as to the same thing which we have not known with [STOP]  some man of the word "reality," in this proposition is the same thing which are [STOP]  and a certain question is said, as it will not to be [STOP]  the same
```

## 4. Extending to Any New Dataset or Pretrained GPT-2 (124M)

```bash
# Run the exact same A/B protocol on any custom .txt dataset:
python3 -m spot_flow_bench.run_experiment --dataset my_corpus --input-txt /path/to/corpus.txt --steps 300

# Run with HP Omen Ollama semantic parsing on a gold slice:
python3 -m spot_flow_bench.parser --dataset my_gold --input-txt /path/to/slice.txt --parser ollama --ollama-url http://192.168.20.50:11434 --ollama-model gemma4:latest

# Fine-tune pretrained HuggingFace GPT-2 (124M) on CUDA GPU (HP Omen):
python3 -m spot_flow_bench.run_experiment --dataset shakespeare --init-from gpt2 --device cuda --steps 500 --batch-size 8 --lr 1e-4
```
