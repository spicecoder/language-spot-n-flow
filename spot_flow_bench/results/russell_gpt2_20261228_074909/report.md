# Spot [Grab] & Flow vs. Standard Causal GPT-2 — Benchmark Report

- **Dataset:** `russell` (`2,775` units, `94,159` GPT-2 BPE tokens, `6,242` pulses)
- **Parser Mode:** `heuristic` | **Mean Grabs/Pulse:** `3.14` (`100.0%` within <= 4 Grabs ceiling) | **Mean Tokens/Pulse:** `15.08`
- **Model Init:** `gpt2` (`n_layer=12`, `n_head=12`, `n_embd=768`, `block_size=256`, `steps=600`) | **Retrofit Controls:** `residual_gate=True`, `mask_anneal_steps=180`, `gate_lr_mult=8.0x`
- **Attention Sparsity (`M_pulse` on Val Split):** **`86.86%`** of standard causal attention pairs pruned (`13.14%` active)
- **Parallel vs. Physical KV-Eviction Equivalence Self-Test:** PASS (`max_abs_diff = 1.19e-07`)

## 1. Quantitative Comparison Across Arms

| Arm | Params | Val Content PPL | Cross-Pulse Anchor PPL (Top-10%) | Router BalAcc (GRAB/FLOW F1) | Mean KV | Peak KV | KV Savings | Distinct-2 | Gen Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal` | 124,440,576 | 27.96 | 14.7 (82.3%) | — | 87.7 | 174.3 | baseline | 0.876 | 134.4 tok/s |
| `m_pulse` | 124,440,576 | 46.87 | 46.4 (68.7%) | — | 13.8 | 32.0 | 84.2% | 0.880 | 126.4 tok/s |
| `spot_flow` | 138,633,228 | 46.40 | 45.3 (68.7%) | 97.5% (97.8/95.5) | 13.1 | 27.7 | 85.1% | 0.847 | 126.9 tok/s |

## 2. Diagnostic Figures

![Loss & Perplexity Curves](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_gpt2_20261228_074909\loss_curves.png)

![KV-Cache Reset Trace](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_gpt2_20261228_074909\kv_cache_trace.png)

![Causal vs M_pulse Attention Mask](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_gpt2_20261228_074909\attention_mask_comparison.png)

## 3. Side-by-Side Generation Comparison (Identical Prompts & Seeds)

### Prompt 1: `Metaphysics, or the attempt to conceive the world as a whole`

**`causal`** *(mean KV=87.5, peak KV=174, stops=10, distinct-2=0.886)*:
```text
Metaphysics, or the attempt to conceive the world as a whole, is an abominable travesty. [STOP] 
And all that it does is prolong our suffering, prolong our sorrows, and prolong the misery of [STOP]  our fellow-men. [STOP] 
I have said this before, and I shall here repeat it again. [STOP] 
The most beautiful aspect of mysticism is its refusal to compromise [STOP]  our notions of reality or of time; [STOP] 
and this refusal is exemplified in the mystic tradition, where the opposition of past and future is [STOP]  the chief object of worship. [STOP] 
The mystic religion, on the other hand, is concerned with a nobler way of life and a nobler vision of the world: [STOP]  it denies the possibility of the shackles of time, of [STOP]  the exile, of the sorrow of childhood, of the world
```

**`m_pulse`** *(mean KV=14.03, peak KV=33, stops=14, distinct-2=0.876)*:
```text
Metaphysics, or the attempt to conceive the world as a whole. [STOP] 
There is a metaphysical problem, namely, the question of time, and this problem is [STOP]  the very real problem of space. [STOP] 
It is not a question of [STOP]  physics: [STOP]  physics. [STOP] 
But whether the answer to this question is a question of [STOP]  causality will be the answer, I shall admit, but I shall not [STOP]  deny that it is a priori. [STOP] 
I do not believe that any two points are causally indistinguishable. [STOP] 
I.e. [STOP] 
The first of these difficulties seems to me to be the problem of [STOP]  what kind of correlation is necessary; [STOP] 
and what we can do is to discover and to enlarge upon it. [STOP] 
the problem of the causal laws of nature, which I believe to be fundamental to much of
```

**`spot_flow`** *(mean KV=12.77, peak KV=28, stops=14, distinct-2=0.772)*:
```text
Metaphysics, or the attempt to conceive the world as a whole. [STOP] 
There is a metaphysical problem, namely, the question of time, and this problem is [STOP]  the very real problem of space. [STOP] 
It is not difficult to imagine an epistemological system analogous to that of [STOP]  the physical world, namely, the question whether there is an infinite number of [STOP]  finite numbers. [STOP] 
If there are infinitely many numbers, there is [STOP]  a finite number of ways that there might be a finite number of [STOP]  infinitely many terms in between [STOP]  each other, and all such numbers are finite. [STOP] 
But this is not the case. [STOP] 
Of course there are some infinite numbers, and that infinity is finite. [STOP] 
For example, there are infinite numbers, infinite numbers, and infinite numbers of [STOP]  collections. [STOP] 
To all these there is an
```

### Prompt 2: `The law of causality, I believe, is a relic of a bygone age,`

**`causal`** *(mean KV=89.5, peak KV=178, stops=12, distinct-2=0.946)*:
```text
The law of causality, I believe, is a relic of a bygone age, of [STOP]  the nineteenth century; [STOP] 
but I think the law itself is not a relic of that day. [STOP] 
I believe, therefore, that it cannot, in the present day, be regarded as adequate to the purpose of [STOP]  modern science--to [STOP]  secure any result whatever for human happiness, or even for the happiness of the world at large. [STOP] 
The problem of causality, at least so far as I know, is, as [STOP]  yet, quite obscure and difficult. [STOP] 
It is an open question whether our present problems are adequately solved, or [STOP]  whether, as Professor Ward asserts, the solutions are so [STOP]  unsatisfactory that they would have no effect on the future of the universe. [STOP] 
The answer to it is clear: [STOP]  there are very definite problems with which the
```

**`m_pulse`** *(mean KV=13.92, peak KV=31, stops=12, distinct-2=0.932)*:
```text
The law of causality, I believe, is a relic of a bygone age, of [STOP]  the supposed law of universal gravitation, which the philosophers and philosophers had [STOP]  denied. [STOP] 
The fact that, until the nineteenth century, this principle, which has inspired many philosophers and philosophers, has remained [STOP]  largely unchanged throughout the eighteenth century, [STOP]  but has led to the practice, in almost all cases, of the more or less exact substitution of [STOP]  pure mathematics. [STOP] 
The philosophy of evolution, where the traditional view that the "evolution" from [STOP]  man to the universe has been the chief source of [STOP]  empirical results has replaced the crude, dogmatic, and sensationalism of the modern pre-eminent philosophers. [STOP] 
Hence the belief that nature is in some sense good, that [STOP]  its ends are quite as clear cut as the ends; [STOP] 
and thus the
```

**`spot_flow`** *(mean KV=14.27, peak KV=31, stops=11, distinct-2=0.912)*:
```text
The law of causality, I believe, is a relic of a bygone age, of [STOP]  the supposed law of universal gravitation, which the philosophers and philosophers had [STOP]  denied. [STOP] 
The fact that, until the nineteenth century, this principle, which has inspired many philosophers and philosophers, has remained [STOP]  largely unchanged throughout the eighteenth century, [STOP]  but has led to the practice, in almost all cases, of the more or less exact substitution of [STOP]  pure mathematics. [STOP] 
The philosophy of evolution, where the traditional view that the "causal law" had been proved by [STOP]  observation and observation has been the chief source of their failure. [STOP] 
It was originally intended that, as a rule, the theory of law would be a priori, without [STOP]  any special considerations, and given sufficiently clear evidence of the correctness of their method. [STOP] 
And it was thus that the proof
```

### Prompt 3: `Knowledge by acquaintance differs from knowledge by description in that`

**`causal`** *(mean KV=86.0, peak KV=171, stops=13, distinct-2=0.795)*:
```text
Knowledge by acquaintance differs from knowledge by description in that it is based upon [STOP]  superficial acquaintance with objects of sense. [STOP] 
It is in those objects of sense in which the acquaintance is lacking that familiarity of [STOP]  sense occurs. [STOP] 
In psychology, for example, the acquaintance with sense gives rise to the sensation of [STOP]  touch; [STOP] 
but the acquaintance of sense is derived from acquaintance with sense-data, not from [STOP]  acquaintance with sense-data. [STOP] 
The fact that sense-data are "sensibilia" does not, I think, [STOP]  impair the objectivity of the theory. [STOP] 
But if sensibilia are to be properly regarded as objects of sense, it must be admitted that they must be [STOP]  not only objects of sense, [STOP]  but also parts of sense. [STOP] 
In the case of space, we have already
```

**`m_pulse`** *(mean KV=13.56, peak KV=32, stops=10, distinct-2=0.832)*:
```text
Knowledge by acquaintance differs from knowledge by description in that of [STOP]  familiarity with the region in which it is situated. [STOP] 
It is in those parts of mathematics which the "things" which are said to be real are to [STOP]  belong to certain class of objects that are associated with sense-data. [STOP] 
The difference between the appearances of a given thing and the appearances of [STOP]  a given thing is data of some kind. [STOP] 
When we speak of "sensibilia" we mean the "perspectives" which we regard as being data of [STOP]  sense-data, and of course objects of perception. [STOP] 
But since the appearance of a thing is very different from the thing itself, it is [STOP]  therefore obvious that they will be objects of inference from sense-data, and that objects of perception which are [STOP]  therefore unreality are to
```

**`spot_flow`** *(mean KV=12.22, peak KV=24, stops=12, distinct-2=0.857)*:
```text
Knowledge by acquaintance differs from knowledge by description in that of [STOP]  familiarity with the region in which it is situated. [STOP] 
It is in those parts of mathematics which the "things" which are said to be real are to [STOP]  belong to certain class of objects that are associated with sense-data. [STOP] 
The fact that the thing in question can be perceived by [STOP]  the senses seems to me to be such as can only be obtained through [STOP]  the various perspectives which are seen by others. [STOP] 
The sense-data of sense-data are not data of sense-data, [STOP]  but we see objects in one place at different times. [STOP] 
Those objects which we call sense-data are [STOP]  therefore not physical, or of course not mental. [STOP]  But they are persistent, in any sense of which we might [STOP]  call sense-data "things,"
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
