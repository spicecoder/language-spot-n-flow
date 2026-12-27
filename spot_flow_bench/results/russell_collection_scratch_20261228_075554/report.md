# Spot [Grab] & Flow vs. Standard Causal GPT-2 — Benchmark Report

- **Dataset:** `russell_collection` (`8,499` units, `270,021` GPT-2 BPE tokens, `18,239` pulses)
- **Parser Mode:** `heuristic` | **Mean Grabs/Pulse:** `3.11` (`100.0%` within <= 4 Grabs ceiling) | **Mean Tokens/Pulse:** `14.8`
- **Model Init:** `scratch` (`n_layer=6`, `n_head=6`, `n_embd=384`, `block_size=256`, `steps=1000`) | **Retrofit Controls:** `residual_gate=False`, `mask_anneal_steps=0`, `gate_lr_mult=1.0x`
- **Attention Sparsity (`M_pulse` on Val Split):** **`86.15%`** of standard causal attention pairs pruned (`13.85%` active)
- **Parallel vs. Physical KV-Eviction Equivalence Self-Test:** PASS (`max_abs_diff = 1.19e-07`)

## 1. Quantitative Comparison Across Arms

| Arm | Params | Val Content PPL | Cross-Pulse Anchor PPL (Top-10%) | Router BalAcc (GRAB/FLOW F1) | Mean KV | Peak KV | KV Savings | Distinct-2 | Gen Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal` | 30,044,928 | 111.57 | 53.3 (66.0%) | — | 87.7 | 174.3 | baseline | 0.783 | 247.4 tok/s |
| `m_pulse` | 30,044,928 | 107.33 | 57.2 (64.4%) | — | 13.1 | 28.7 | 85.0% | 0.847 | 234.4 tok/s |
| `spot_flow` | 31,821,318 | 113.99 | 59.0 (64.3%) | 97.5% (98.2/96.3) | 13.1 | 27.3 | 85.1% | 0.841 | 213.5 tok/s |

## 2. Diagnostic Figures

![Loss & Perplexity Curves](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_collection_scratch_20261228_075554\loss_curves.png)

![KV-Cache Reset Trace](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_collection_scratch_20261228_075554\kv_cache_trace.png)

![Causal vs M_pulse Attention Mask](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\russell_collection_scratch_20261228_075554\attention_mask_comparison.png)

## 3. Side-by-Side Generation Comparison (Identical Prompts & Seeds)

### Prompt 1: `Metaphysics, or the attempt to conceive the world as a whole`

**`causal`** *(mean KV=87.5, peak KV=174, stops=11, distinct-2=0.804)*:
```text
Metaphysics, or the attempt to conceive the world as a whole system of [STOP]  the world. [STOP] 
The universe of the view of the world and ideal and matter, and which is [STOP]  less precise, and the study which, is only good and the world of [STOP]  matter. [STOP] 
Let us suppose that life is more or less subjective than anything, and in the whole, and the universe of man must [STOP]  our present. [STOP] 
The philosophy of the world is always believed by which a world is a belief that a priorioms are [STOP]  not to the world. [STOP] 
Thus our sense is real world which we may be given, and what is a very great and the universe of [STOP]  the objects, or for all that this point from the world of the sense must be made [STOP]  the fact of mind, and that, though at any reason is to
```

**`m_pulse`** *(mean KV=12.97, peak KV=31, stops=11, distinct-2=0.905)*:
```text
Metaphysics, or the attempt to conceive the world as a whole, [STOP]  but the space of physics have become the same; [STOP] 
And it is only in general, that the most of [STOP]  the other hand, an ideal, nor the world which they are not quite identical. [STOP] 
Let us suppose that images remain more or less of the whole, [STOP]  but the whole of which we can see, and the general idea is derived from [STOP]  the other, they therefore always occur in the same way as a causal law. [STOP] 
But if there were many men, all such objects are more and less real than [STOP]  they may be seen by no means less real. [STOP] 
The same thing is a certain difference between the sort of physical and physical world, and the laws which are [STOP]  only. [STOP] 
The whole set of words of all such questions are different
```

**`spot_flow`** *(mean KV=12.94, peak KV=25, stops=11, distinct-2=0.858)*:
```text
Metaphysics, or the attempt to conceive the world as a whole system of [STOP]  the world. [STOP] 
and the fact that his actions are in the greatest set of facts, which is [STOP]  less precise than the other hand, it is only known to be. [STOP] 
When the table are known, we are dealing with the sun, it will rise to have been [STOP]  and that it is the light, and the particular to which the whole world has been [STOP]  the world of desire, which is the whole of the nature of [STOP]  the past, or in many cases, the actual world which is called [STOP]  real, and not only to be true. [STOP] 
In the first lecture it is this that the problem of a certain sort is [STOP]  rather than any one of the laws of the world. [STOP] 
That is, however, at least at any rate, the
```

### Prompt 2: `The law of causality, I believe, is a relic of a bygone age,`

**`causal`** *(mean KV=89.5, peak KV=178, stops=11, distinct-2=0.878)*:
```text
The law of causality, I believe, is a relic of a bygone age, of [STOP]  the case, and the great and the present day from an end of [STOP]  mind, which is a mere name, [STOP]  but he means that he cannot be a more vague without any other. [STOP] 
This may be urged to be true in general [STOP]  a large part of the same thing, when the more familiar, the more or [STOP]  a certain particular, like all of the same sort of the word "thing" as a series, "sensibilia" in [STOP]  the particular sense-datum that the same sense are of the same as the other in [STOP]  the one of the other thing. [STOP] 
A law is possible, and which are in some moment, in which the case of [STOP]  view of a certain sense, is not in some given place [STOP]  the laws of the
```

**`m_pulse`** *(mean KV=12.95, peak KV=26, stops=10, distinct-2=0.765)*:
```text
The law of causality, I believe, is a relic of a bygone age, of [STOP]  the history of the world, and the most the world itself is not a very great difficulty. [STOP] 
In order to begin with the world of animals, we cannot [STOP]  observe, and may be regarded as part of the world as a rule, [STOP]  but its desires and the world, and the whole world cannot be regarded as much of a view of space. [STOP] 
"The world of the world of the world is a good, and the nature of [STOP]  logic, and the knowledge that the belief has been taken as many and their being true. [STOP] 
In this way the world of thought is a good, and of course possible reason [STOP]  for their general observation, we have to find what others must [STOP]  not be able to take any account of the world which we mean by [STOP]  the
```

**`spot_flow`** *(mean KV=12.83, peak KV=27, stops=11, distinct-2=0.885)*:
```text
The law of causality, I believe, is a relic of a bygone age, of [STOP]  the cause, and the effect seems to be the cause and not. [STOP] 
and if this is not a true point, it is necessary--in [STOP] 
But when we see a word 'two and are mortal'. [STOP] 
If we remember, the relation between the belief and the sensation when we have acquainted with the belief or [STOP]  a universal, which is not logically true, [STOP]  but the word "this occurred." It is therefore, in a case, when I say [STOP]  that it is true. [STOP] 
It is the relation which is called the thought in my friend's love [STOP]  and the words whether if this or is possible. [STOP] 
This is the relation of the judgment, what is what I am said to be [STOP]  that the denotation, which we mean the event which
```

### Prompt 3: `Knowledge by acquaintance differs from knowledge by description in that`

**`causal`** *(mean KV=86.0, peak KV=171, stops=12, distinct-2=0.667)*:
```text
Knowledge by acquaintance differs from knowledge by description in that they are acquainted with [STOP]  acquaintance. [STOP] 
When I believe that of the object in the so [STOP]  my arm, I can be acquainted with my room, or [STOP]  acquaintance. [STOP] 
There is a knowledge concerning the table with the table, of the table, and I am acquainted with my table which can be [STOP]  exist, so on, but I am acquainted with sense-data in this, as [STOP]  which I am acquainted. [STOP] 
That is acquaintance with the table is my table exists is acquainted with the table is [STOP]  the table of see. [STOP] 
Thus if my table is not the sense-data, [STOP]  but I am acquainted with it might not acquainted with my table, the table with which I am acquainted with in my table. [STOP] 
For the sense-data which we have acquaintance
```

**`m_pulse`** *(mean KV=13.46, peak KV=29, stops=12, distinct-2=0.871)*:
```text
Knowledge by acquaintance differs from knowledge by description in that they are in [STOP]  the proposition 'the author of Waverley'. [STOP] 
This relation is to an occurrence of "real" and "real" which is [STOP]  a sensation. [STOP] 
If we see that the colour is so-and-so, we have a knowledge of [STOP]  which the colour can be known. [STOP] 
The question whether "the so-and-so" is, as this phrase, is not quite simple, [STOP]  but not the past. [STOP] 
It follows that if any colour is to be the object of [STOP]  something which we have acquainted. [STOP] 
It seems to be observed that the relation 'in' is a description or of [STOP]  the denotation of a word or a constituent. [STOP] 
A man who is merely a relation of a person's body will make
```

**`spot_flow`** *(mean KV=13.46, peak KV=30, stops=13, distinct-2=0.781)*:
```text
Knowledge by acquaintance differs from knowledge by description in that they are [STOP]  not really being acquainted with it. [STOP] 
Thus, for the relation of the judgment is impossible to [STOP]  regard to the existence of the meaning or [STOP]  acquaintance. [STOP] 
There is a relation between the belief-so and the object which we know [STOP]  which the thing is not the same of the belief. [STOP] 
The question is that there is no sense-data in [STOP]  which we are acquainted, and this sense-data will have acquaintance with the belief-datum, and with [STOP]  which we call it, and we are acquainted with one else, namely, the sense-data. [STOP] 
This is the same thing that we shall not know the relation of [STOP]  the existence of the description which is constituents in [STOP]  which we are acquainted. [STOP] 
The other proposition we have to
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
