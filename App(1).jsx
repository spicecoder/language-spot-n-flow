import React, { useState, useEffect, useRef } from 'react';

const STIMULUS_BANK = [
  {
    id: 'T1-01',
    tier: 'Tier 1: Concrete Kinetic',
    text: 'The wolf lunged across the snow.',
  },
  {
    id: 'T2-01',
    tier: 'Tier 2: State Transformation',
    text: 'Cold rain turned the dry dust into thick mud.',
  },
  {
    id: 'T3-01',
    tier: 'Tier 3: Compressed Anchor',
    text: 'The barking dog scared the birds away.',
  },
  {
    id: 'T4-01',
    tier: 'Tier 4: Abstract Equivalence',
    text: 'The earth moves but the energy is its mass multiplied by velocity of light.',
  },
  {
    id: 'T5-01',
    tier: 'Tier 5: Unbounded Stream (Boundary Test)',
    text: 'a heavy branch hangs over the path the wind blows hard the wood snaps',
  },
];

const SYSTEM_PROMPT = `
You are a cognitive linguistics engine analyzing sentences purely through animal cognition traits: Spot [Grab], Flow, and Cognitive Stop [Reset].
Ignore all traditional grammar (nouns, verbs, syntax) and computer science tokens.

Rules:
1. Break the input sentence into an ordered sequence of segments from start to stop.
2. Classify each segment as:
   - "GRAB": A static observational anchor, object, state, sub-anchor, or compressed constant held in working memory.
   - "FLOW": A directional vector, kinetic movement, state transformation, pivot/hinge, equivalence lock, or scaling force.
3. Indicate if a cognitive "stopResetAfter": true occurs immediately after a segment (where working memory closes a completed trajectory and resets).
4. Classify the overall sentence into one Pattern Category (e.g., "Kinetic Arc", "State-Change Arc", "Multi-Pulse Pivot", "Equivalence Balance", "Multi-Event Stream").

Return ONLY valid JSON matching this exact schema:
{
  "patternCategory": "string",
  "cognitiveSummary": "string",
  "sequence": [
    {
      "id": 1,
      "text": "exact phrase from sentence",
      "type": "GRAB",
      "subType": "string",
      "stopResetAfter": false,
      "cognitionNote": "brief explanation of what the mind does here"
    }
  ]
}
`;

export default function App() {
  const [apiKey, setApiKey] = useState('');
  const [volunteerId, setVolunteerId] = useState('SUBJ-001');
  const [backgroundGroup, setBackgroundGroup] = useState('Group A: Non-Linguist');
  const [selectedStimulusIdx, setSelectedStimulusIdx] = useState(0);
  const [customSentence, setCustomSentence] = useState(STIMULUS_BANK[0].text);
  const [stimulusTier, setStimulusTier] = useState(STIMULUS_BANK[0].tier);

  const [stage, setStage] = useState('IDLE');
  const [tokens, setTokens] = useState([]);
  const [reactionTimeMs, setReactionTimeMs] = useState(0);
  const startTimeRef = useRef(null);

  const [loadingAI, setLoadingAI] = useState(false);
  const [aiError, setAiError] = useState('');
  const [aiResult, setAiResult] = useState(null);
  const [alignmentScore, setAlignmentScore] = useState(null);
  const [discrepancyReason, setDiscrepancyReason] = useState('Full Resonance');
  const [volunteerNotes, setVolunteerNotes] = useState('');

  const [trials, setTrials] = useState(() => {
    try {
      const saved = localStorage.getItem('spot_flow_empirical_v2');
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem('spot_flow_empirical_v2', JSON.stringify(trials));
    } catch {
      // ignore storage quota errors
    }
  }, [trials]);

  const handleSelectPreset = (idx) => {
    setSelectedStimulusIdx(idx);
    setCustomSentence(STIMULUS_BANK[idx].text);
    setStimulusTier(STIMULUS_BANK[idx].tier);
    setStage('IDLE');
    setAiResult(null);
  };

  const startBlindTrial = () => {
    const cleanWords = customSentence.trim().split(/\s+/).filter(Boolean);
    if (cleanWords.length === 0) return;

    const initialTokens = cleanWords.map((word, index) => ({
      index,
      word,
      tag: 'NONE',
      resetAfter: index === cleanWords.length - 1,
    }));

    setTokens(initialTokens);
    setAiResult(null);
    setAiError('');
    setAlignmentScore(null);
    setVolunteerNotes('');
    setDiscrepancyReason('Full Resonance');
    setStage('STAGE1_BLIND');
    startTimeRef.current = performance.now();
  };

  const cycleTokenTag = (idx) => {
    if (stage !== 'STAGE1_BLIND') return;
    setTokens((prev) =>
      prev.map((t) => {
        if (t.index !== idx) return t;
        const nextTag =
          t.tag === 'NONE' ? 'GRAB' : t.tag === 'GRAB' ? 'FLOW' : 'NONE';
        return { ...t, tag: nextTag };
      })
    );
  };

  const toggleResetBoundary = (idx) => {
    if (stage !== 'STAGE1_BLIND') return;
    setTokens((prev) =>
      prev.map((t) =>
        t.index === idx ? { ...t, resetAfter: !t.resetAfter } : t
      )
    );
  };

  const computeMaxGrabsPerPulse = (tokenList) => {
    let maxGrabs = 0;
    let currentGrabs = 0;
    let inGrabSpan = false;

    tokenList.forEach((t) => {
      if (t.tag === 'GRAB') {
        if (!inGrabSpan) {
          currentGrabs += 1;
          inGrabSpan = true;
        }
      } else {
        inGrabSpan = false;
      }
      if (t.resetAfter) {
        if (currentGrabs > maxGrabs) maxGrabs = currentGrabs;
        currentGrabs = 0;
        inGrabSpan = false;
      }
    });
    if (currentGrabs > maxGrabs) maxGrabs = currentGrabs;
    return maxGrabs;
  };

  const computeAlignment = (humanTokens, aiSequence) => {
    const aiWordTags = [];
    aiSequence.forEach((seg) => {
      const words = seg.text.trim().split(/\s+/).filter(Boolean);
      words.forEach(() => aiWordTags.push(seg.type));
    });

    const compareLen = Math.min(humanTokens.length, aiWordTags.length);
    if (compareLen === 0) return 0;

    let matches = 0;
    for (let i = 0; i < compareLen; i++) {
      if (humanTokens[i].tag === aiWordTags[i]) {
        matches += 1;
      }
    }
    return Math.round((matches / humanTokens.length) * 100);
  };

  const lockStage1AndRevealAI = async () => {
    const elapsed = Math.round(performance.now() - startTimeRef.current);
    setReactionTimeMs(elapsed);
    setStage('STAGE2_COMPARE');

    if (!apiKey.trim()) {
      setAiError(
        'No API key entered—Stage 1 human data is locked and ready to save, or add an OpenAI API key above to run AI comparison.'
      );
      return;
    }

    setLoadingAI(true);
    setAiError('');

    try {
      const response = await fetch('https://api.openai.com/v1/chat/completions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey.trim()}`,
        },
        body: JSON.stringify({
          model: 'gpt-4o-mini',
          temperature: 0.1,
          response_format: { type: 'json_object' },
          messages: [
            { role: 'system', content: SYSTEM_PROMPT },
            { role: 'user', content: `Analyze this sentence: "${customSentence.trim()}"` },
          ],
        }),
      });

      if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.error?.message || 'LLM API request failed');
      }

      const data = await response.json();
      const parsed = JSON.parse(data.choices[0].message.content);
      setAiResult(parsed);

      const score = computeAlignment(tokens, parsed.sequence || []);
      setAlignmentScore(score);
    } catch (err) {
      setAiError(err.message);
    } finally {
      setLoadingAI(false);
    }
  };

  const formatHumanSignature = (tokenList) => {
    const parts = [];
    let currentType = null;
    let currentWords = [];

    tokenList.forEach((t) => {
      if (t.tag !== currentType) {
        if (currentType && currentType !== 'NONE') {
          parts.push(`[${currentType}: ${currentWords.join(' ')}]`);
        }
        currentType = t.tag;
        currentWords = [t.word];
      } else {
        currentWords.push(t.word);
      }

      if (t.resetAfter) {
        if (currentType && currentType !== 'NONE') {
          parts.push(`[${currentType}: ${currentWords.join(' ')}]`);
        }
        parts.push('[STOP-RESET]');
        currentType = null;
        currentWords = [];
      }
    });

    if (currentType && currentType !== 'NONE') {
      parts.push(`[${currentType}: ${currentWords.join(' ')}]`);
    }
    return parts.join(' -> ');
  };

  const saveEmpiricalTrial = () => {
    const maxGrabs = computeMaxGrabsPerPulse(tokens);
    const stopCount = tokens.filter((t) => t.resetAfter).length;
    const humanSig = formatHumanSignature(tokens);
    const aiSig = aiResult
      ? aiResult.sequence
          .map(
            (s) =>
              `[${s.type}: ${s.text}]${s.stopResetAfter ? ' -> [STOP-RESET]' : ''}`
          )
          .join(' -> ')
      : 'NOT_RUN';

    const record = {
      trialId: trials.length + 1,
      timestamp: new Date().toISOString(),
      volunteerId: volunteerId.trim() || 'ANON',
      backgroundGroup,
      stimulusTier,
      sentence: customSentence.trim(),
      reactionTimeMs,
      maxGrabsPerPulse: maxGrabs,
      stopResetCount: stopCount,
      humanSignature: humanSig,
      aiCategory: aiResult?.patternCategory || 'N/A',
      aiSignature: aiSig,
      humanAiAlignmentPct: alignmentScore !== null ? alignmentScore : 'N/A',
      discrepancyReason,
      volunteerNotes: volunteerNotes.trim(),
    };

    setTrials([record, ...trials]);
    setStage('IDLE');
    setAiResult(null);
  };

  const exportDataset = (format) => {
    if (trials.length === 0) return;
    let content = '';
    let mimeType = '';
    let filename = `spot-flow-lab-data-${Date.now()}`;

    if (format === 'json') {
      content = JSON.stringify(trials, null, 2);
      mimeType = 'application/json';
      filename += '.json';
    } else {
      const headers = [
        'TrialID',
        'Timestamp',
        'VolunteerID',
        'BackgroundGroup',
        'StimulusTier',
        'Sentence',
        'ReactionTime_ms',
        'MaxGrabsPerPulse',
        'StopResetCount',
        'HumanPulseSignature',
        'AI_PatternCategory',
        'AI_PulseSignature',
        'Human_AI_Alignment_Pct',
        'DiscrepancyClassification',
        'VolunteerNotes',
      ];
      const rows = trials.map((t) => [
        t.trialId,
        t.timestamp,
        `"${t.volunteerId}"`,
        `"${t.backgroundGroup}"`,
        `"${t.stimulusTier}"`,
        `"${t.sentence.replace(/"/g, '""')}"`,
        t.reactionTimeMs,
        t.maxGrabsPerPulse,
        t.stopResetCount,
        `"${t.humanSignature.replace(/"/g, '""')}"`,
        `"${t.aiCategory}"`,
        `"${t.aiSignature.replace(/"/g, '""')}"`,
        t.humanAiAlignmentPct,
        `"${t.discrepancyReason}"`,
        `"${t.volunteerNotes.replace(/"/g, '""')}"`,
      ]);
      content = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
      mimeType = 'text/csv';
      filename += '.csv';
    }

    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
  };

  const avgRt =
    trials.length > 0
      ? Math.round(
          trials.reduce((acc, t) => acc + t.reactionTimeMs, 0) / trials.length
        )
      : 0;
  const scoredTrials = trials.filter((t) => typeof t.humanAiAlignmentPct === 'number');
  const avgAlignment =
    scoredTrials.length > 0
      ? Math.round(
          scoredTrials.reduce((acc, t) => acc + t.humanAiAlignmentPct, 0) /
            scoredTrials.length
        )
      : 0;
  const avgMaxGrabs =
    trials.length > 0
      ? (
          trials.reduce((acc, t) => acc + t.maxGrabsPerPulse, 0) / trials.length
        ).toFixed(1)
      : '0.0';

  return (
    <div style={styles.container}>
      <header style={styles.header}>
        <div>
          <h1 style={{ margin: 0, fontSize: '22px' }}>
            Spot [Grab] & Flow — Blind Psycholinguistic Protocol
          </h1>
          <p style={styles.subtitle}>
            Two-Stage Empirical Harness: Blind Human Cognitive Segmentation → LLM Alignment & Working-Memory Metrics
          </p>
        </div>
        <div style={styles.kpiBar}>
          <div style={styles.kpiBox}>
            <span style={styles.kpiLabel}>Trials</span>
            <strong>{trials.length}</strong>
          </div>
          <div style={styles.kpiBox}>
            <span style={styles.kpiLabel}>Mean RT</span>
            <strong>{avgRt} ms</strong>
          </div>
          <div style={styles.kpiBox}>
            <span style={styles.kpiLabel}>Grabs/Pulse</span>
            <strong>{avgMaxGrabs}</strong>
          </div>
          <div style={styles.kpiBox}>
            <span style={styles.kpiLabel}>Human-AI Match</span>
            <strong>{avgAlignment}%</strong>
          </div>
        </div>
      </header>

      <section style={styles.card}>
        <div style={styles.grid3}>
          <div>
            <label style={styles.label}>Participant ID</label>
            <input
              type="text"
              value={volunteerId}
              onChange={(e) => setVolunteerId(e.target.value)}
              style={styles.input}
            />
          </div>
          <div>
            <label style={styles.label}>Participant Cohort</label>
            <select
              value={backgroundGroup}
              onChange={(e) => setBackgroundGroup(e.target.value)}
              style={styles.input}
            >
              <option value="Group A: Non-Linguist">Group A: Non-Linguist / General</option>
              <option value="Group B: Linguistics/CS Trained">Group B: Linguistics / CS Trained</option>
            </select>
          </div>
          <div>
            <label style={styles.label}>OpenAI API Key (Stage 2 Reveal Only)</label>
            <input
              type="password"
              placeholder="sk-... (Optional for Stage 1)"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              style={styles.input}
            />
          </div>
        </div>

        <div style={{ marginTop: '14px' }}>
          <label style={styles.label}>Select Benchmark Stimulus Tier</label>
          <div style={styles.presetRow}>
            {STIMULUS_BANK.map((item, idx) => (
              <button
                key={item.id}
                onClick={() => handleSelectPreset(idx)}
                style={
                  selectedStimulusIdx === idx
                    ? styles.presetBtnActive
                    : styles.presetBtn
                }
              >
                {item.id}
              </button>
            ))}
          </div>
          <input
            type="text"
            value={customSentence}
            onChange={(e) => {
              setCustomSentence(e.target.value);
              setStimulusTier('Custom Stimulus');
            }}
            style={{ ...styles.input, marginTop: '8px', fontWeight: '500' }}
          />
        </div>

        {stage === 'IDLE' && (
          <button onClick={startBlindTrial} style={styles.primaryBtn}>
            ▶ Begin Stage 1 Blind Trial (Start Timer)
          </button>
        )}
      </section>

      {stage !== 'IDLE' && (
        <section style={styles.card}>
          <div style={styles.rowBetween}>
            <span style={styles.stageBadge}>
              {stage === 'STAGE1_BLIND'
                ? 'STAGE 1: BLIND HUMAN TAGGING (AI LOCKED)'
                : `STAGE 1 LOCKED (${reactionTimeMs} ms)`}
            </span>
            <span style={styles.metaText}>
              Max Grabs in Single Pulse: <strong>{computeMaxGrabsPerPulse(tokens)}</strong>
            </span>
          </div>

          {stage === 'STAGE1_BLIND' && (
            <div style={styles.instructionBox}>
              <strong>Participant Instructions (No Grammar Rules):</strong>
              <ul style={{ margin: '6px 0 0 18px', padding: 0 }}>
                <li>
                  Click a word once for <span style={styles.inlineGrab}>SPOT [GRAB]</span> (an anchor or object your mind locks onto and holds steady).
                </li>
                <li>
                  Click twice for <span style={styles.inlineFlow}>FLOW</span> (movement, directional pull, or change).
                </li>
                <li>
                  Click the <strong>|</strong> divider between words to mark a <span style={styles.inlineStop}>STOP [RESET]</span> where the event resolves and your mind clears.
                </li>
              </ul>
            </div>
          )}

          <div style={styles.tokenCanvas}>
            {tokens.map((t, idx) => (
              <React.Fragment key={t.index}>
                <button
                  onClick={() => cycleTokenTag(idx)}
                  disabled={stage !== 'STAGE1_BLIND'}
                  style={{
                    ...styles.wordPill,
                    ...(t.tag === 'GRAB'
                      ? styles.pillGrab
                      : t.tag === 'FLOW'
                      ? styles.pillFlow
                      : styles.pillNone),
                  }}
                >
                  <span style={styles.pillTag}>{t.tag === 'NONE' ? '·' : t.tag}</span>
                  <span style={styles.pillWord}>{t.word}</span>
                </button>

                <button
                  onClick={() => toggleResetBoundary(idx)}
                  disabled={stage !== 'STAGE1_BLIND'}
                  title="Toggle Cognitive STOP [Reset] Boundary"
                  style={
                    t.resetAfter ? styles.boundaryActive : styles.boundaryIdle
                  }
                >
                  {t.resetAfter ? 'STOP' : '|'}
                </button>
              </React.Fragment>
            ))}
          </div>

          {stage === 'STAGE1_BLIND' && (
            <button onClick={lockStage1AndRevealAI} style={styles.lockBtn}>
              🔒 Lock Human Annotation & Reveal Stage 2 AI Model
            </button>
          )}
        </section>
      )}

      {stage === 'STAGE2_COMPARE' && (
        <section style={styles.card}>
          <div style={styles.rowBetween}>
            <h3 style={{ margin: 0 }}>Stage 2: Empirical Comparison & Reconciliation</h3>
            {alignmentScore !== null && (
              <span style={styles.alignmentBadge}>
                Token-Level Alignment: <strong>{alignmentScore}%</strong>
              </span>
            )}
          </div>

          <div style={styles.compareBox}>
            <div style={styles.compareLabel}>Human Blind Pulse Signature:</div>
            <div style={styles.signatureText}>{formatHumanSignature(tokens)}</div>
          </div>

          {loadingAI && <p style={styles.metaText}>Querying LLM cognitive decomposition...</p>}
          {aiError && <p style={styles.error}>{aiError}</p>}

          {aiResult && (
            <div style={{ ...styles.compareBox, background: '#f8fafc' }}>
              <div style={styles.compareLabel}>
                LLM Cognitive Pulse ({aiResult.patternCategory}):
              </div>
              <div style={styles.graphContainer}>
                {aiResult.sequence.map((seg) => (
                  <React.Fragment key={seg.id}>
                    <div
                      style={
                        seg.type === 'GRAB' ? styles.grabNode : styles.flowNode
                      }
                    >
                      <div style={styles.nodeHeader}>
                        {seg.type} · {seg.subType}
                      </div>
                      <div style={styles.nodeText}>"{seg.text}"</div>
                      <div style={styles.nodeNote}>{seg.cognitionNote}</div>
                    </div>
                    {seg.stopResetAfter && (
                      <div style={styles.stopNode}>STOP<br />RESET</div>
                    )}
                  </React.Fragment>
                ))}
              </div>
            </div>
          )}

          <div style={styles.grid2}>
            <div>
              <label style={styles.label}>Discrepancy Classification</label>
              <select
                value={discrepancyReason}
                onChange={(e) => setDiscrepancyReason(e.target.value)}
                style={styles.input}
              >
                <option value="Full Resonance">Full Resonance (Human & AI Match)</option>
                <option value="Compression Difference">
                  Compression Difference (Merged vs. Split Grab)
                </option>
                <option value="Reset Boundary Shift">
                  Reset Boundary Shift (Different STOP placement)
                </option>
                <option value="Anchor vs Flow Ambiguity">
                  Anchor vs. Flow Ambiguity
                </option>
              </select>
            </div>
            <div>
              <label style={styles.label}>Researcher / Participant Observation Note</label>
              <input
                type="text"
                placeholder="e.g., Participant grouped 'barking dog' as single Grab..."
                value={volunteerNotes}
                onChange={(e) => setVolunteerNotes(e.target.value)}
                style={styles.input}
              />
            </div>
          </div>

          <button onClick={saveEmpiricalTrial} style={styles.confirmBtn}>
            ✓ Commit Trial to Empirical Dataset
          </button>
        </section>
      )}

      <section style={styles.card}>
        <div style={styles.rowBetween}>
          <h3 style={{ margin: 0 }}>Recorded Experimental Trials ({trials.length})</h3>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button onClick={() => exportDataset('csv')} style={styles.secondaryBtn}>
              ⬇ Export Lab CSV
            </button>
            <button onClick={() => exportDataset('json')} style={styles.secondaryBtn}>
              ⬇ Export JSON
            </button>
          </div>
        </div>

        {trials.length === 0 ? (
          <p style={styles.metaText}>
            No trials recorded yet. Click "Begin Stage 1 Blind Trial" to collect data.
          </p>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={styles.table}>
              <thead>
                <tr>
                  <th style={styles.th}>#</th>
                  <th style={styles.th}>Subject</th>
                  <th style={styles.th}>Tier</th>
                  <th style={styles.th}>RT (ms)</th>
                  <th style={styles.th}>Max Grabs</th>
                  <th style={styles.th}>Match</th>
                  <th style={styles.th}>Discrepancy Code</th>
                </tr>
              </thead>
              <tbody>
                {trials.map((t) => (
                  <tr key={t.trialId}>
                    <td style={styles.td}>{t.trialId}</td>
                    <td style={styles.td}>{t.volunteerId}</td>
                    <td style={styles.td}>{t.stimulusTier}</td>
                    <td style={styles.td}>{t.reactionTimeMs}</td>
                    <td style={styles.td}>{t.maxGrabsPerPulse}</td>
                    <td style={styles.td}>
                      {typeof t.humanAiAlignmentPct === 'number'
                        ? `${t.humanAiAlignmentPct}%`
                        : 'N/A'}
                    </td>
                    <td style={styles.td}>{t.discrepancyReason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

const styles = {
  container: { maxWidth: '1120px', margin: '0 auto', padding: '20px', fontFamily: 'system-ui, sans-serif', color: '#0f172a' },
  header: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px', borderBottom: '2px solid #cbd5e1', paddingBottom: '16px', marginBottom: '20px' },
  subtitle: { color: '#475569', margin: '4px 0 0 0', fontSize: '14px' },
  kpiBar: { display: 'flex', gap: '10px' },
  kpiBox: { background: '#f1f5f9', border: '1px solid #cbd5e1', borderRadius: '6px', padding: '8px 12px', display: 'flex', flexDirection: 'column', alignItems: 'center', minWidth: '75px' },
  kpiLabel: { fontSize: '11px', color: '#64748b', textTransform: 'uppercase' },
  card: { background: '#fff', border: '1px solid #cbd5e1', borderRadius: '8px', padding: '18px', marginBottom: '18px', boxShadow: '0 1px 2px rgba(0,0,0,0.04)' },
  grid3: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px' },
  grid2: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '12px', marginTop: '14px' },
  rowBetween: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', flexWrap: 'wrap', gap: '8px' },
  label: { display: 'block', fontSize: '12px', fontWeight: '700', color: '#334155', marginBottom: '5px' },
  input: { width: '100%', padding: '8px 10px', borderRadius: '6px', border: '1px solid #94a3b8', fontSize: '14px', boxSizing: 'border-box' },
  presetRow: { display: 'flex', gap: '6px', flexWrap: 'wrap' },
  presetBtn: { padding: '5px 10px', borderRadius: '4px', border: '1px solid #cbd5e1', background: '#f8fafc', cursor: 'pointer', fontSize: '12px', fontWeight: '600' },
  presetBtnActive: { padding: '5px 10px', borderRadius: '4px', border: '1px solid #0f172a', background: '#0f172a', color: '#fff', cursor: 'pointer', fontSize: '12px', fontWeight: '600' },
  primaryBtn: { marginTop: '14px', background: '#0f172a', color: '#fff', border: 'none', padding: '10px 18px', borderRadius: '6px', fontWeight: '600', cursor: 'pointer' },
  lockBtn: { marginTop: '16px', background: '#2563eb', color: '#fff', border: 'none', padding: '11px 20px', borderRadius: '6px', fontWeight: '700', cursor: 'pointer' },
  confirmBtn: { marginTop: '14px', background: '#15803d', color: '#fff', border: 'none', padding: '10px 18px', borderRadius: '6px', fontWeight: '600', cursor: 'pointer' },
  secondaryBtn: { background: '#f1f5f9', color: '#0f172a', border: '1px solid #cbd5e1', padding: '7px 12px', borderRadius: '6px', fontWeight: '600', cursor: 'pointer', fontSize: '13px' },
  stageBadge: { background: '#fef3c7', color: '#92400e', padding: '5px 10px', borderRadius: '4px', fontSize: '12px', fontWeight: '800' },
  alignmentBadge: { background: '#dcfce7', color: '#166534', padding: '5px 12px', borderRadius: '999px', fontSize: '13px' },
  instructionBox: { background: '#f8fafc', borderLeft: '4px solid #2563eb', padding: '10px 14px', fontSize: '13px', marginBottom: '14px', lineHeight: '1.5' },
  inlineGrab: { background: '#dbeafe', color: '#1e40af', padding: '1px 6px', borderRadius: '4px', fontWeight: '700' },
  inlineFlow: { background: '#fef3c7', color: '#92400e', padding: '1px 6px', borderRadius: '4px', fontWeight: '700' },
  inlineStop: { background: '#fee2e2', color: '#991b1b', padding: '1px 6px', borderRadius: '4px', fontWeight: '700' },
  tokenCanvas: { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '6px', padding: '16px', background: '#f8fafc', border: '1px solid #cbd5e1', borderRadius: '8px' },
  wordPill: { display: 'flex', flexDirection: 'column', alignItems: 'center', padding: '8px 12px', borderRadius: '6px', cursor: 'pointer', minWidth: '58px', transition: 'all 0.1s' },
  pillNone: { background: '#ffffff', border: '2px solid #cbd5e1', color: '#334155' },
  pillGrab: { background: '#eff6ff', border: '2px solid #2563eb', color: '#1e3a8a' },
  pillFlow: { background: '#fffbeb', border: '2px dashed #d97706', color: '#78350f' },
  pillTag: { fontSize: '10px', fontWeight: '800', letterSpacing: '0.05em', marginBottom: '2px' },
  pillWord: { fontSize: '16px', fontWeight: '600' },
  boundaryIdle: { background: 'transparent', border: '1px dashed #cbd5e1', color: '#94a3b8', borderRadius: '4px', padding: '10px 6px', cursor: 'pointer', fontSize: '12px', fontWeight: '700' },
  boundaryActive: { background: '#dc2626', border: '1px solid #991b1b', color: '#fff', borderRadius: '4px', padding: '10px 7px', cursor: 'pointer', fontSize: '11px', fontWeight: '800' },
  compareBox: { border: '1px solid #e2e8f0', borderRadius: '6px', padding: '12px', marginBottom: '12px' },
  compareLabel: { fontSize: '12px', fontWeight: '700', color: '#475569', marginBottom: '6px' },
  signatureText: { fontFamily: 'monospace', fontSize: '13px', color: '#0f172a', lineHeight: '1.5' },
  graphContainer: { display: 'flex', gap: '8px', overflowX: 'auto', paddingBottom: '6px' },
  grabNode: { minWidth: '165px', background: '#eff6ff', border: '2px solid #2563eb', borderRadius: '6px', padding: '8px' },
  flowNode: { minWidth: '165px', background: '#fffbeb', border: '2px dashed #d97706', borderRadius: '6px', padding: '8px' },
  stopNode: { display: 'flex', alignItems: 'center', justifyContent: 'center', background: '#fee2e2', border: '2px solid #dc2626', color: '#991b1b', borderRadius: '6px', padding: '8px', fontSize: '11px', fontWeight: '800', textAlign: 'center' },
  nodeHeader: { fontSize: '10px', fontWeight: '800', color: '#475569' },
  nodeText: { fontSize: '14px', fontWeight: '700', margin: '4px 0' },
  nodeNote: { fontSize: '11px', color: '#475569' },
  error: { color: '#b91c1c', fontSize: '13px', marginTop: '8px' },
  metaText: { fontSize: '13px', color: '#64748b' },
  table: { width: '100%', borderCollapse: 'collapse', fontSize: '13px', marginTop: '8px' },
  th: { textAlign: 'left', padding: '8px', borderBottom: '2px solid #cbd5e1', background: '#f8fafc' },
  td: { padding: '8px', borderBottom: '1px solid #e2e8f0' },
};
