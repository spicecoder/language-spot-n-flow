# Spot [Grab] & Flow vs. Standard Causal GPT-2 — Benchmark Report

- **Dataset:** `shakespeare` (`16,268` units, `351,374` GPT-2 BPE tokens, `24,302` pulses)
- **Parser Mode:** `heuristic` | **Mean Grabs/Pulse:** `2.4` (`100.0%` within <= 4 Grabs ceiling) | **Mean Tokens/Pulse:** `14.46`
- **Model Init:** `scratch` (`n_layer=4`, `n_head=4`, `n_embd=128`, `block_size=128`, `steps=60`)
- **Attention Sparsity (`M_pulse` on Val Split):** **`80.06%`** of standard causal attention pairs pruned (`19.94%` active)
- **Parallel vs. Physical KV-Eviction Equivalence Self-Test:** PASS (`max_abs_diff = 1.19e-07`)

## 1. Quantitative Comparison Across Arms

| Arm | Params | Val Content Loss | Val Content PPL | Router Acc / F1 | Mean KV Cache | Peak KV Cache | KV Savings vs Causal | Distinct-2 | Gen Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal` | 7,242,752 | 6.3442 | 569.15 | — | 46.7 | 92.3 | baseline | 0.525 | 43.7 tok/s |
| `m_pulse` | 7,242,752 | 6.3674 | 582.56 | — | 35.8 | 79.7 | 23.4% | 0.278 | 60.4 tok/s |
| `spot_flow` | 7,375,364 | 6.3140 | 552.24 | 76.6% / 86.7% | 31.3 | 73.0 | 32.9% | 0.391 | 62.1 tok/s |

## 2. Diagnostic Figures

![Loss & Perplexity Curves](/Users/pronabpal/QuickLab/PurposeObsrvationExploration/Spo&FlowinSentence/language-spot-n-flow/spot_flow_bench/results/shakespeare_scratch_20261227_212115/loss_curves.png)

![KV-Cache Reset Trace](/Users/pronabpal/QuickLab/PurposeObsrvationExploration/Spo&FlowinSentence/language-spot-n-flow/spot_flow_bench/results/shakespeare_scratch_20261227_212115/kv_cache_trace.png)

![Causal vs M_pulse Attention Mask](/Users/pronabpal/QuickLab/PurposeObsrvationExploration/Spo&FlowinSentence/language-spot-n-flow/spot_flow_bench/results/shakespeare_scratch_20261227_212115/attention_mask_comparison.png)

## 3. Side-by-Side Generation Comparison (Identical Prompts & Seeds)

### Prompt 1: `First Citizen: / Before we proceed any further,`

**`causal`** *(mean KV=45.5, peak KV=90, stops=8, distinct-2=0.451)*:
```text
First Citizen:
Before we proceed any further,; [STOP]  but, [STOP] 

and, [STOP] 



I. [STOP] 












 but, I,. [STOP] 
TheEN, [STOP] 
IEN. [STOP] 









It you of have,:

If,:



S:I! [STOP]
```

**`m_pulse`** *(mean KV=36.61, peak KV=80, stops=1, distinct-2=0.231)*:
```text
First Citizen:
Before we proceed any further, [STOP] 
 but










IL,C











 but



IIENEN




But











HD













II
```

**`spot_flow`** *(mean KV=23.94, peak KV=61, stops=2, distinct-2=0.416)*:
```text
First Citizen:
Before we proceed any further, [STOP] 
 butEN



EN




ILButC








I:
EN



IIENEN


IENBut
First to! is, have,



H'I, [STOP] 








S:II:
```

### Prompt 2: `KING RICHARD II: / What must the king do now?`

**`causal`** *(mean KV=47.5, peak KV=94, stops=7, distinct-2=0.556)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 
 the the so:

But,, your? [STOP] 







and; [STOP] 




KING,:


The. [STOP] 

H, is. [STOP] 







And:


What the is by; [STOP] 

DUS:

I, and,? [STOP]
```

**`m_pulse`** *(mean KV=35.59, peak KV=80, stops=1, distinct-2=0.269)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 
 the





 but but











H





KING




:A







I of





 I













:




,
```

**`spot_flow`** *(mean KV=34.89, peak KV=79, stops=1, distinct-2=0.359)*:
```text
KING RICHARD II:
What must the king do now? to [STOP] 


:

But: but











H
I

:IIKEI


:A.


H

I:






 I:


:

You




US:

I:
,:
```

### Prompt 3: `ROMEO: / But soft, what light through yonder window`

**`causal`** *(mean KV=47.0, peak KV=93, stops=5, distinct-2=0.568)*:
```text
ROMEO:
But soft, what light through yonder window, this,,: [STOP] 





First your to my; [STOP] 



KING' to [STOP] 





I of her, her:



You, the to a and you, [STOP] 






If,:


H:





O to; [STOP] I, you is
```

**`m_pulse`** *(mean KV=35.11, peak KV=79, stops=1, distinct-2=0.333)*:
```text
ROMEO:
But soft, what light through yonder window, [STOP] 
 but:.





First your' my but














I

IO:BBR:



KING











:




I










IEN youI
```

**`spot_flow`** *(mean KV=35.11, peak KV=79, stops=1, distinct-2=0.397)*:
```text
ROMEO:
But soft, what light through yonder window, [STOP] 
 but:






First

I:




KING





I

I of
IO:BBR:


ENKING


,II



OL
:




I:
I:


IEN

IENESI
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
