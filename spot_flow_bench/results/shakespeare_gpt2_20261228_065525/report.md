# Spot [Grab] & Flow vs. Standard Causal GPT-2 — Benchmark Report

- **Dataset:** `shakespeare` (`16,268` units, `351,374` GPT-2 BPE tokens, `24,302` pulses)
- **Parser Mode:** `heuristic` | **Mean Grabs/Pulse:** `2.4` (`100.0%` within <= 4 Grabs ceiling) | **Mean Tokens/Pulse:** `14.46`
- **Model Init:** `gpt2` (`n_layer=4`, `n_head=4`, `n_embd=192`, `block_size=256`, `steps=400`)
- **Attention Sparsity (`M_pulse` on Val Split):** **`86.06%`** of standard causal attention pairs pruned (`13.94%` active)
- **Parallel vs. Physical KV-Eviction Equivalence Self-Test:** PASS (`max_abs_diff = 1.19e-07`)

## 1. Quantitative Comparison Across Arms

| Arm | Params | Val Content PPL | Cross-Pulse Anchor PPL (Top-10%) | Router BalAcc (GRAB/FLOW F1) | Mean KV | Peak KV | KV Savings | Distinct-2 | Gen Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal` | 124,440,576 | 29.55 | 9.3 (82.9%) | — | 86.7 | 172.3 | baseline | 0.663 | 159.5 tok/s |
| `m_pulse` | 124,440,576 | 41.34 | 30.1 (68.9%) | — | 13.7 | 35.0 | 84.2% | 0.824 | 155.0 tok/s |
| `spot_flow` | 138,624,012 | 43.98 | 34.1 (66.6%) | 92.8% (95.4/84.6) | 13.6 | 30.7 | 84.3% | 0.804 | 144.8 tok/s |

## 2. Diagnostic Figures

![Loss & Perplexity Curves](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_gpt2_20261228_065525\loss_curves.png)

![KV-Cache Reset Trace](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_gpt2_20261228_065525\kv_cache_trace.png)

![Causal vs M_pulse Attention Mask](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_gpt2_20261228_065525\attention_mask_comparison.png)

## 3. Side-by-Side Generation Comparison (Identical Prompts & Seeds)

### Prompt 1: `First Citizen: / Before we proceed any further,`

**`causal`** *(mean KV=85.5, peak KV=170, stops=13, distinct-2=0.733)*:
```text
First Citizen:
Before we proceed any further, you must go to your house: [STOP]  we shall have the place ready in the evening; [STOP] 
and you shall meet him shortly. [STOP] 

Second Citizen:
I'll be your general, and have the duke by the king [STOP]  for myself. [STOP] 

First Citizen:
I'll go with him; [STOP] 
I must meet him shortly. [STOP] 

First Citizen:
O, that's bad enough! [STOP] 
what better are you? [STOP] 

First Citizen:
Well, good sir, to hear you talk. [STOP] 

First Citizen:
Why, 'tis bad enough, and what better! [STOP] 

First Citizen:
I would you had done worse to the people; [STOP] 
for if, as I know, they had [STOP]  more confidence
```

**`m_pulse`** *(mean KV=12.59, peak KV=25, stops=10, distinct-2=0.765)*:
```text
First Citizen:
Before we proceed any further, our commonwealth, we need not have a word of; [STOP] 

DUKE VINCENTIO:
I must say that your honour has not gone with the Romans; [STOP] 
and I have the duke out of my country. [STOP] 
and who shall be your king? [STOP] 

LADY CAPULET:
So far is she as to take the crown. [STOP] 

DUCHESS OF YORK:
Yes, my Lord, I am. [STOP] 

LEONTES:
Ay, well met. [STOP] 

LEONTES:
My lord, it is done! [STOP] 

LEONTES:
Ay, so it shall be; [STOP] 
for now you have heard me, Lord. [STOP] 

DUCHESS
```

**`spot_flow`** *(mean KV=12.34, peak KV=25, stops=13, distinct-2=0.767)*:
```text
First Citizen:
Before we proceed any further, sir. [STOP] 

LEONTES:
My lord, I have no words; [STOP] 
The general is dead, and is now dead. [STOP] 

GLOUCESTER:
I have. [STOP] 

First Citizen:
Nay, but see me: [STOP]  I'll meet him at once. [STOP] 

FRIAR LAURENCE:
Why, it is well done: [STOP]  I will speak with you. [STOP] 

BRUTUS:
I' the very opposite: [STOP]  What was the matter with you? [STOP] 

HASTINGS:
My lord, it is done! [STOP] 

LEONTES:
Away from him! [STOP] 
the queen will now. [STOP] 

BUCKINGHAM:
I have much to
```

### Prompt 2: `KING RICHARD II: / What must the king do now?`

**`causal`** *(mean KV=87.5, peak KV=174, stops=15, distinct-2=0.681)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 

LEONTES:
I have been the king's counsellor. [STOP] 

LEONTES:
I have [STOP]  but so much as been sent home from France: [STOP]  but now is the king not home? [STOP] 
I am a soldier and king, [STOP]  But I am not a soldier. [STOP] 

LEONTES:
The king is no king; [STOP] 
I am no soldier: [STOP]  yet, as he speaks, I am a king. [STOP] 

LEONTES:
I would be king; [STOP] 
but you, as you spoke, are not a king now. [STOP] 

LEONTES:
Sir, your majesty and I have heard that [STOP]  the king is going to England: [STOP]  I have heard [STOP]  but a whisper,
```

**`m_pulse`** *(mean KV=14.57, peak KV=46, stops=12, distinct-2=0.864)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 
First King:
I'll tell him where the king lies. [STOP] 
GLOUCESTER:
I'll, my lord. [STOP] 

CORIOLANUS:
My lord, what a thing he must do! [STOP] 

NORFOLK:
It should be easy. [STOP] 

KING EDWARD IV:
The king of England hath been at the foot of one of the great waves, And he hath not made, I say, a good deal of surfeit to [STOP]  the king. [STOP] 

First Senator:
Not so as to [STOP]  his good, nor to his general's good, If [STOP]  he may be in favour, but by what [STOP] 

KING RICHARD III:
And I [STOP]  I'll see [STOP]
```

**`spot_flow`** *(mean KV=15.13, peak KV=36, stops=9, distinct-2=0.84)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 

LEONTES:
Ay, for the king's sake, I will not be able to do it. [STOP] 

LEONTES:
Ay, but we, and all the rest, are content to give [STOP]  for your good [STOP]  for his death. [STOP] 

WARWICK:
Well, but not 'twere good enough. [STOP] 

EDWARD:
I hope no one shall say that, as he speaks, you are not a very high officer. [STOP] 

QUEEN ELIZABETH:
It was my father's brother who was slain. [STOP] 

CLARENCE:
'Tis plain, sir, and I am sure that he will be a man of good conscience. [STOP] 

DUKE VINC
```

### Prompt 3: `ROMEO: / But soft, what light through yonder window`

**`causal`** *(mean KV=87.0, peak KV=173, stops=13, distinct-2=0.575)*:
```text
ROMEO:
But soft, what light through yonder window Will light the way? [STOP] 

RIVERS:
No light; [STOP] 
there is no light. [STOP] 

RIVERS:
Away with our bodies. [STOP] 

RIVERS:
Come on, good John; [STOP] 
here you go, in this little garden! [STOP] 
Come on, good John, stay with me. [STOP] 

JOHN OF GAUNT:
This way is away; [STOP] 
and I know not whence we come. [STOP] 

RIVERS:
I'll follow you. [STOP] 

JOHN OF GAUNT:
Come, good John, stay with me. [STOP] 

RIVERS:
Come, good John, stay... with me. [STOP] 
No light, no light: [STOP]  you were made of glass,
```

**`m_pulse`** *(mean KV=13.9, peak KV=34, stops=12, distinct-2=0.844)*:
```text
ROMEO:
But soft, what light through yonder window Will be shed [STOP]  the sun to stir it up; [STOP] 
And for what purpose? [STOP] 
O, who stands here? [STOP] 
And how, my lord, do these things keep the sun from hot? [STOP] 
And if it prove no more, I'll make this day a bed of [STOP]  warm blood. [STOP] 
The moon shines in the sky And the sun shines in the sky. [STOP] 
GLOUCESTER:
The gods know not what we do here, [STOP]  but I'll make them stand as a king. [STOP] 

CORIOLANUS:
What is this, sir? [STOP] 

SICINIUS:
No! [STOP] 

PARIS:
My lord, I never saw thee so proud, So unvouched with thy
```

**`spot_flow`** *(mean KV=13.28, peak KV=31, stops=10, distinct-2=0.805)*:
```text
ROMEO:
But soft, what light through yonder window Will be shed [STOP]  the most profound thing, Which I believe he is his wife's heir. [STOP] 

BUCKINGHAM:
And how, my lord, I have been told, will I be brought on with so much speed of [STOP]  for you. [STOP] 

KING RICHARD II:
So, Warwick, I'll be brief. [STOP] 

KING EDWARD IV:
This is the way. [STOP] 

BENVOLIO:
Ay, if I have any more. [STOP] 

First Senator:
We will have no more of this. [STOP] 

SICINIUS:
What, then, shall I be? [STOP] 

SICINIUS:
Amen. [STOP] 
For me, Lord Bolingbroke,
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
