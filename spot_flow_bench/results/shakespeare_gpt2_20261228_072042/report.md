# Spot [Grab] & Flow vs. Standard Causal GPT-2 — Benchmark Report

- **Dataset:** `shakespeare` (`16,268` units, `351,374` GPT-2 BPE tokens, `24,302` pulses)
- **Parser Mode:** `heuristic` | **Mean Grabs/Pulse:** `2.4` (`100.0%` within <= 4 Grabs ceiling) | **Mean Tokens/Pulse:** `14.46`
- **Model Init:** `gpt2` (`n_layer=12`, `n_head=12`, `n_embd=768`, `block_size=256`, `steps=800`) | **Retrofit Controls:** `residual_gate=True`, `mask_anneal_steps=240`, `gate_lr_mult=8.0x`
- **Attention Sparsity (`M_pulse` on Val Split):** **`86.06%`** of standard causal attention pairs pruned (`13.94%` active)
- **Parallel vs. Physical KV-Eviction Equivalence Self-Test:** PASS (`max_abs_diff = 1.19e-07`)

## 1. Quantitative Comparison Across Arms

| Arm | Params | Val Content PPL | Cross-Pulse Anchor PPL (Top-10%) | Router BalAcc (GRAB/FLOW F1) | Mean KV | Peak KV | KV Savings | Distinct-2 | Gen Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal` | 124,440,576 | 29.65 | 9.4 (82.7%) | — | 86.7 | 172.3 | baseline | 0.629 | 147.7 tok/s |
| `m_pulse` | 124,440,576 | 39.49 | 27.0 (72.4%) | — | 13.4 | 29.7 | 84.5% | 0.807 | 142.7 tok/s |
| `spot_flow` | 138,633,228 | 37.93 | 24.3 (73.1%) | 96.3% (97.6/91.5) | 13.2 | 29.3 | 84.8% | 0.760 | 109.4 tok/s |

## 2. Diagnostic Figures

![Loss & Perplexity Curves](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_gpt2_20261228_072042\loss_curves.png)

![KV-Cache Reset Trace](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_gpt2_20261228_072042\kv_cache_trace.png)

![Causal vs M_pulse Attention Mask](C:\Users\prona\Documents\TechnicalRef\QuickResearchDev\SpotnFlow\language-spot-n-flow\spot_flow_bench\results\shakespeare_gpt2_20261228_072042\attention_mask_comparison.png)

## 3. Side-by-Side Generation Comparison (Identical Prompts & Seeds)

### Prompt 1: `First Citizen: / Before we proceed any further,`

**`causal`** *(mean KV=85.5, peak KV=170, stops=13, distinct-2=0.733)*:
```text
First Citizen:
Before we proceed any further, you must go to your house: [STOP]  we shall have nothing to do in it. [STOP] 
You shall know that my father was a gentleman of honour: [STOP]  he was a good friend to my father; [STOP] 
and, by the advice of many friends, did much to [STOP]  secure his success. [STOP] 

First Citizen:
I must confess, it is true; [STOP] 
and I'll confess it: [STOP]  I have seen with a thousand eyes such sights as yours: [STOP]  but I cannot convey all my knowledge to you till I know the truth. [STOP] 

Second Citizen:
I must confess, it is true; [STOP] 
and I will confess: [STOP]  I have seen a thousand eyes such sights as yours; [STOP] 
but I cannot convey all my knowledge to you till I see
```

**`m_pulse`** *(mean KV=13.39, peak KV=30, stops=11, distinct-2=0.824)*:
```text
First Citizen:
Before we proceed any further, our common consul, I will have the right to call his majesty in [STOP]  and if you take away his honour, his honour is cut off. [STOP] 

GLOUCESTER:
I have the duke out of my service, To be a king in [STOP]  the king; [STOP] 
And, though he be a man, he's a fool; [STOP] 
and that I shall be the cause To levy a general with a thousand words and call [STOP]  his majesty The people's king; [STOP] 
The Duke of Warwick, To lay such hands upon him, Who would make [STOP]  him a king. [STOP] 

LEONTES:
I do intend this. [STOP] 

LEONTES:
But now you have heard, I think, of the king. [STOP]
```

**`spot_flow`** *(mean KV=13.07, peak KV=29, stops=11, distinct-2=0.703)*:
```text
First Citizen:
Before we proceed any further, you must know the cause. [STOP] 

First Senator:
I'll bear him hence. [STOP] 

First Senator:
I'll go with him to Saint Alban: [STOP]  he has found some help. [STOP] 

LUCIO:
Nay, go see him: [STOP]  will he meet you at once? [STOP] 

FRIAR LAURENCE:
Why, sir, I hope that he shall come to you. [STOP] 

First Senator:
I am come to request him. [STOP] 

First Senator:
He hath a warrant to visit your chamber. [STOP] 

First Senator:
I think Senator, I would him: [STOP]  he is sent forth to the Marcius, And the Marcius will not let him alone. [STOP] 

First Senator:
```

### Prompt 2: `KING RICHARD II: / What must the king do now?`

**`causal`** *(mean KV=87.5, peak KV=174, stops=12, distinct-2=0.422)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 

LEONTES:
I have been the king's counsellor. [STOP] 

PETRUCHIO:
What? [STOP] 

LEONTES:
O, you have been the counsellor! [STOP] 
I am a king. [STOP] 

PETRUCHIO:
A king! [STOP] 

LEONTES:
And king! [STOP] 
I am no king: [STOP]  yet, as he speaks, you are no king. [STOP] 

PETRUCHIO:
Why, then you are no king. [STOP] 

LEONTES:
I am a king. [STOP] 

PETRUCHIO:
Why, then you are no king. [STOP] 

LEONTES:
Yet I'll be king
```

**`m_pulse`** *(mean KV=13.22, peak KV=28, stops=10, distinct-2=0.738)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 

KING RICHARD II:
Well, well, sir, I will not answer his request. [STOP] 

KING RICHARD III:
Ay, but we, and Edward the king's heirs, are of much power: [STOP]  Edward is too young; [STOP] 
and I should be more than Henry the king's son; [STOP] 
And yet they are no more than kings, kings of England: [STOP]  They that do not succeed cannot be made king. [STOP] 

KING RICHARD III:
Who would dare to do this? [STOP] 
Therefore, good brother, send me to the Tower. [STOP] 

KING RICHARD III:
Then, Warwick, what shall be done? [STOP] 

KING RICHARD III:
Ay, if I may
```

**`spot_flow`** *(mean KV=13.49, peak KV=31, stops=12, distinct-2=0.687)*:
```text
KING RICHARD II:
What must the king do now? [STOP] 
I am content to do so. [STOP] 

LEONTES:
I speak not for myself. [STOP] 

LEONTES:
I, I, my sovereign, and my queen, Will henceforward not to be a king. [STOP] 

LEONTES:
It shall be more than that: [STOP]  though 'tis a good thing, I am no king. [STOP] 
I am no king: [STOP]  I do believe it. [STOP] 
I have a very high regard for you. [STOP] 

LEONTES:
I'll make you my friend again, as well as your child's. [STOP] 

LEONTES:
Sir, your highness, what's the matter? [STOP] 

LEONTES:
And I [STOP]  for a woman.
```

### Prompt 3: `ROMEO: / But soft, what light through yonder window`

**`causal`** *(mean KV=87.0, peak KV=173, stops=13, distinct-2=0.733)*:
```text
ROMEO:
But soft, what light through yonder window Will lighten her eyes? [STOP] 
She will not come. [STOP] 

LUCIO:
You will not, my lord; [STOP] 
And yet you must. [STOP] 

LUCIO:
Why then, sweet lady, The eyes of all are in mine; [STOP] 
And no whit of them shall be seen, [STOP]  But you shall hear. [STOP] 

LUCIO:
O, this is the way: [STOP]  I know not whence we come, [STOP]  But I am sure it is [STOP]  but this sea. [STOP] 

LUCIO:
O, this is the way! [STOP] 

VIRGILIA:
Nay, I do love thee, sir, I love thee well. [STOP] 

VOLUMNIA:
Marry
```

**`m_pulse`** *(mean KV=13.58, peak KV=31, stops=10, distinct-2=0.859)*:
```text
ROMEO:
But soft, what light through yonder window Will lighten her eyes when she's gone? [STOP] 

BENVOLIO:
I'll send a messenger: [STOP]  go and look in the vault, and I will send you hither: [STOP]  There is something very dear within me. [STOP] 

HERMIONE:
O, no! [STOP] 

RATCLIFF:
No, I will not be here, either; [STOP] 
for this is his name: [STOP]  'Mum, we'll meet 't again, sweet brother, I'll never be satisfied. [STOP] 

MONTAGUE:
I'll be your witness, and I'll show you how to prove it. [STOP] 

FRIAR LAURENCE:
Ay, and never I will be so mad! [STOP] 

MAM
```

**`spot_flow`** *(mean KV=13.08, peak KV=28, stops=12, distinct-2=0.891)*:
```text
ROMEO:
But soft, what light through yonder window Will lighten her eyes? [STOP] 
She will make thee a traitor to the king; [STOP] 
I will kill her: [STOP]  And in that she'll win The crown. [STOP] 

LUCIO:
Why then, my lady, The duke's daughter, and daughter's child! [STOP] 

LUCIO:
O, you wicked usurp; [STOP] 
thou hast dishonoured my daughter: [STOP]  for which I plead, I'll yield you my love, and I'll show you [STOP]  her the fairest and most fair one. [STOP] 
And now, by my own confession, thou wilt be her husband's wife or [STOP]  if she come to the throne with me. [STOP] 

CLIFFORD:
A thousand times, Lord Hastings. [STOP] 
O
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
