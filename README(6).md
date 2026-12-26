# Spot [Grab] & Flow — Empirical Psycholinguistic Lab

Clean, standalone ReactJS + Vite application for running the **Two-Stage Blind Spot/Flow Cognitive Segmentation Protocol** with human volunteers.

## Folder Setup

Create a project directory and place the downloaded files into the following structure:

```text
spot-flow-lab/
├── index.html
├── package.json
├── README.md
└── src/
    ├── App.jsx
    └── main.jsx
```

## Quick Start

1. Open a terminal inside `spot-flow-lab/`.
2. Install dependencies:
   ```bash
   npm install
   ```
3. Start the local lab server:
   ```bash
   npm run dev
   ```
4. Open the local URL shown in the terminal (typically `http://localhost:5173`).

## Experimental Workflow

- **Stage 1 (Blind Human Tagging):** Select a benchmark tier (or enter a custom sentence) and click **Begin Stage 1 Blind Trial**. The millisecond timer starts immediately while the LLM remains locked. Volunteers click words to tag `GRAB` or `FLOW` and click `|` dividers to mark `STOP [RESET]` boundaries.
- **Stage 2 (AI Reveal & Alignment):** Click **Lock Human Annotation & Reveal Stage 2 AI Model** to record reaction time, inspect the LLM's cognitive pulse graph, score token-level alignment, and export all empirical metrics to CSV or JSON.
cont - https://www.google.com/search?client=firefox-b-d&hs=f0qB&sca_esv=735863b49be0b17d&sxsrf=AKL5yDh_t9HlKKUmszqd7UuNXHpBUhZNSA%3A1798123441959&fbs=ACAhTvwdifjn2dKXmjtOfBxVFl_koHVe5RLSnJlTH2QYaq_YVWJKALjCNlIJviHEZmQkH1v1IylBOpPm18D8DkH_-qmmcn0rdClunLHOmDrtNnGEl9y7kCQT3xiP9QbJ1up9QGGyK6EunBenc0sqsTOAZX3cvR93lAFEpYxJghw5MIcAOQ0Yong9cWIS41zMJtw5DH0mDmqZzZwi2fV5apQw48l74-NLbA&ntc=1&cs=0&sa=X&ved=2ahUKEwjBjJToo-yYAxU5slYBHQaECTYQ2J8OegQIERAD&atvm=1&biw=871&bih=539&dpr=2&q=A+sentence+is+a+sentence+%2C+has+a+start+and+stop+for+a+reason+that+resonates+with+human+cognition+and+its+innate+spot+%5Bgrab%5D+and+flow+ability+%2C+which+is%2C+it+has+observational+data+points+%5Bgrab%5D+and+a+flow+part+or+directional+component+in+it.+Human+develop+these+through+observation+of++patterns+and+its+ability+to+repeat%2C+using+those+two+cognition+traits.+lets+look+at+a+sentence+in+a+brand+new+way+-+no+grammar+%2C+no+token-+just+spot+and+flow+traits+of+living+animals&mtid=qHQva-mCNsja2roP7fvj-QY&mstk=AUtExfDyosnEX6oP4FFWUgku0wHZP9PsXIpPevtREIeNh1YBJPA4VMUoNGRk_X-zMtswDq7GtPMxeyRWVTUSS7sOHApeXeCwtbeZBn1ZM4Z-cEFhDOX7JyE1yqJuB5wWimC5-e64M0uw8b8Ym1Z3DmJWBHEY6b9E6GVqRuU&csuir=1&udm=50
-------------
sample - egmentation on the Tiny Shakespeare corpus:
• prepare_shakespeare_spot_flow.py: Downloads the full ~1.1 MB Tiny Shakespeare corpus when run locally on your machine (and includes an offline Coriolanus opening scene fallback), extracts dramatic utterances, segments them into Spot [Grab] anchors, Flow directional vectors, and [STOP-RESET] boundaries, and verifies working-memory density (Mean Grabs per Pulse: 2.20, landing squarely inside your predicted 2–4 biological window).
• shakespeare_spot_flow_train.csv: Formatted with the exact HumanPulseSignature column expected by train_spot_flow_lora.py, so you can pass csv_path="shakespeare_spot_flow_train.csv" directly into your LoRA fine-tuning loop.
• shakespeare_spot_flow_train.jsonl: Structured JSONL pulse records (speaker, segments, pulseSignature, maxGrabsPerPulse) ready for custom nanoGPT attention-mask training.
Would you like to:
• Modify nanoGPT's model.py (CausalSelfAttention class) directly so Karpathy's GPT architecture enforces your M_pulse attention mask and [STOP] KV-cache reset on shakespeare_spot_flow_train.jsonl?
