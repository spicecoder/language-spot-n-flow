# Spot [Grab] & Flow vs. Standard Causal GPT-2 — Benchmark Report

- **Dataset:** `shakespeare` (`16,268` units, `351,374` GPT-2 BPE tokens, `24,302` pulses)
- **Parser Mode:** `heuristic` | **Mean Grabs/Pulse:** `2.4` (`100.0%` within <= 4 Grabs ceiling) | **Mean Tokens/Pulse:** `14.46`
- **Model Init:** `scratch` (`n_layer=6`, `n_head=6`, `n_embd=384`, `block_size=256`, `steps=1000`)
- **Attention Sparsity (`M_pulse` on Val Split):** **`85.88%`** of standard causal attention pairs pruned (`14.12%` active)
- **Parallel vs. Physical KV-Eviction Equivalence Self-Test:** PASS (`max_abs_diff = 1.19e-07`)

## 1. Quantitative Comparison Across Arms

| Arm | Params | Val Content PPL | Cross-Pulse Anchor PPL (Top-10%) | Router BalAcc (GRAB/FLOW F1) | Mean KV | Peak KV | KV Savings | Distinct-2 | Gen Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal` | 30,044,928 | 113.89 | 84.9 (59.1%) | — | 86.7 | 172.3 | baseline | 0.740 | 268.9 tok/s |
| `m_pulse` | 30,044,928 | 117.89 | 95.6 (55.6%) | — | 13.6 | 31.7 | 84.4% | 0.834 | 277.8 tok/s |
| `spot_flow` | 31,821,318 | 110.89 | 83.8 (59.2%) | 96.2% (97.8/92.3) | 13.9 | 33.3 | 83.9% | 0.748 | 243.9 tok/s |

## 2. Diagnostic Figures

![Loss & Perplexity Curves](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_scratch_20261228_065021\loss_curves.png)

![KV-Cache Reset Trace](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_scratch_20261228_065021\kv_cache_trace.png)

![Causal vs M_pulse Attention Mask](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_scratch_20261228_065021\attention_mask_comparison.png)

## 3. Side-by-Side Generation Comparison (Identical Prompts & Seeds)

### Prompt 1: `First Citizen: / Before we proceed any further,`

**`causal`** *(mean KV=85.5, peak KV=170, stops=11, distinct-2=0.682)*:
```text
First Citizen:
Before we proceed any further, our general you, we are, have we shall not so. [STOP] 

Second Citizen:
The general is not, that we are here? [STOP] 

Third Citizen:
Do you have done. [STOP] 

Third Citizen:
My lord, my lord, if you were done. [STOP] 

First Citizen:
I must not believe it. [STOP] 

First Citizen:
O, that we know's the Roman. [STOP] 

Third Citizen:
I am come, we all, in our general was born. [STOP] 

Second Citizen:
What is no; [STOP] 
for the gods do't, they are we are all: [STOP]  the state we are to the court to the people; [STOP] 
for if, we have, that we will [STOP]  though we
```

**`m_pulse`** *(mean KV=13.49, peak KV=32, stops=10, distinct-2=0.859)*:
```text
First Citizen:
Before we proceed any further, Or any thing to die. [STOP] 

First Senator:
I'll bear your grace in our house, sir, and to say he shall die. [STOP] 

ESCALUS:
I have. [STOP] 

First Citizen:
Nay, sir, if you were a little of such power, we should have, I would not a fool [STOP]  it is a man; [STOP] 
and that be not a little-made man: [STOP]  But that his prayers are in his own, they are in our house and will appear, [STOP]  not of the people, To make your brother your good uncle Gaunt, and your brother, When [STOP]  your mother's daughter: [STOP]  you shall be gone to the people; [STOP] 
for if, as I know, you shall have me so
```

**`spot_flow`** *(mean KV=12.78, peak KV=29, stops=12, distinct-2=0.714)*:
```text
First Citizen:
Before we proceed any further, sir. [STOP] 

Third Citizen:
I think so, I'll bear no issue. [STOP] 

First Citizen:
I'll tell you an't, nor I had a man: [STOP]  he can. [STOP] 

First Citizen:
Nay, sir, if you were not a kind of [STOP]  but what we have, I am not true. [STOP] 

First Servingman:
I saw him. [STOP] 
I would the better had have done. [STOP] 

First Servingman:
No, sir: [STOP]  I have heard you think, with an hour what he hath heard [STOP]  but it is not so. [STOP] 

Third Servingman:
Marry, my lord, then comes not so. [STOP] 

First Servingman:
This is the other:
```

### Prompt 2: `KING RICHARD II: / What must the king do now?`

**`causal`** *(mean KV=87.5, peak KV=174, stops=9, distinct-2=0.787)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 
O, thou canst thou know? [STOP] 

RICHARD:
'Tis a prince, that name, The royal queen, When thou dothst thou, and I saw thee. [STOP] 

QUEEN:
If ever, and thou wilt, I shouldst have thee hence: [STOP]  'twas, I say 'em. [STOP] 

KING RICHARD III:
Here's name, he dost thou, I say'st, and like an ungraced, To be [STOP]  him. [STOP] 

QUEEN ELIZABETH:
O, if you be a king,-- [STOP] 

QUEEN ELIZABETH:
So shall be so, the king I had; [STOP] 
I will not
```

**`m_pulse`** *(mean KV=13.55, peak KV=29, stops=10, distinct-2=0.725)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 

GLOUCESTER:
O, that thy hand should I were not dead To [STOP]  thy head. [STOP] 

QUEEN ELIZABETH:
What is't that when is the king? [STOP] 

QUEEN MARGARET:
No, when thou art too much: [STOP]  But 'twere to me thy father. [STOP] 

KING RICHARD III:
Here's the matter, where's the news? [STOP] 

KING EDWARD IV:
Come, Warwick, be it not? [STOP] 

KING RICHARD II:
Then now, lords, I say. [STOP] 

QUEEN MARGARET:
What, dost thou have thy love? [STOP] 

KING EDWARD IV:
```

**`spot_flow`** *(mean KV=14.31, peak KV=33, stops=11, distinct-2=0.851)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 
I am not [STOP]  for a man, Which now there in this prince I will speak. [STOP] 

KING RICHARD III:
My lord, I will do't, and let it be. [STOP] 

HENRY BOLINGBROKE:
My lord, I should have too much: [STOP]  though 'twere to me; [STOP] 
And that I do think so well I'll entreat you, And not believe me to thy person; [STOP] 
Thou hast been so too good, I will be so much to make [STOP]  my friend? [STOP] 

DUKE OF YORK:
I do not, madam. [STOP] 

DUCHESS OF YORK:
So do I, then, I beseech you'll see [STOP]
```

### Prompt 3: `ROMEO: / But soft, what light through yonder window`

**`causal`** *(mean KV=87.0, peak KV=173, stops=10, distinct-2=0.752)*:
```text
ROMEO:
But soft, what light through yonder window of his love? [STOP] 

MERCUTIO:
What is too? [STOP] 

ROMEO:
Well, what says? [STOP] 

MERCUTIO:
I will not that is so. [STOP] 

MERCUTIO:
Not there be a man of love so. [STOP] 

ROMEO:
Thou can I would you'll say, thou hast [STOP]  But that's as one of the world. [STOP] 

ROMEO:
O, I'll die to her, that love'st, [STOP]  But thou art a trow; [STOP] 
and, thou wilt, to bed, ere thou wast, And make the poor word of [STOP]  a man'st, That never spursed in the ground, That thou hast no
```

**`m_pulse`** *(mean KV=13.61, peak KV=34, stops=12, distinct-2=0.918)*:
```text
ROMEO:
But soft, what light through yonder window of his love! [STOP] 

GLOUCESTER:
He's in the news, my Lord of Warwick: [STOP]  And in his highness' day to do thine eyes, And not so [STOP]  I do not say it. [STOP] 

HERMIONE:
And what can we do? [STOP] 
The one is my heart that can have; [STOP] 
The king is not worth, [STOP]  yet it is no more [STOP]  but they say, we'll meet 't us our friends. [STOP] 

KING RICHARD II:
As well as I can, my lord, I am in love, [STOP]  my son's wife, That all his head is a word in his bed, And in this good time I will bear [STOP]  thee to-morrow; [STOP]
```

**`spot_flow`** *(mean KV=14.75, peak KV=38, stops=10, distinct-2=0.678)*:
```text
ROMEO:
But soft, what light through yonder window of his love! [STOP] 

MERCUTIO:
What must be? [STOP] 
I'll send a match by him: [STOP]  I'll be my sweet lord. [STOP] 

MERCUTIO:
Good nurse, look in the word: [STOP]  he shall be much in the night of anon. [STOP] 

MERCUTIO:
Then, sir, good is a villain there, that's a little of the world. [STOP] 

MERCUTIO:
Then, in the morning, sir, and so, as it was a very well-wixt a man. [STOP] 

MERCUTIO:
I must be a poor man. [STOP] 

MERCUTIO:
Pray, fain, make me a fool; [STOP]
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
