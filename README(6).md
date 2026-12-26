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
