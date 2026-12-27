import React, { useState, useEffect, useRef } from 'react';

const DEFAULT_STIMULUS_BANK = [
  {
    id: 'T1-01',
    tier: 'Tier 1: Concrete Kinetic',
    text: 'The wolf lunged across the snow.',
    expectedSignature: '[GRAB: The wolf] -> [FLOW: lunged across] -> [GRAB: the snow.] -> [STOP-RESET]',
    focus: 'Baseline Spot -> Spatial Flow -> Spot alignment',
  },
  {
    id: 'T2-01',
    tier: 'Tier 2: State Transformation',
    text: 'Cold rain turned the dry dust into thick mud.',
    expectedSignature: '[GRAB: Cold rain] -> [FLOW: turned] -> [GRAB: the dry dust] -> [FLOW: into] -> [GRAB: thick mud.] -> [STOP-RESET]',
    focus: 'Causal push + state-change threshold across 3 Grabs',
  },
  {
    id: 'T3-01',
    tier: 'Tier 3: Compressed Anchor',
    text: 'The barking dog scared the birds away.',
    expectedSignature: '[GRAB: The barking dog] -> [FLOW: scared] -> [GRAB: the birds] -> [FLOW: away.] -> [STOP-RESET]',
    focus: 'Habitual Spot+Flow ("barking dog") fused into 1 Grab',
  },
  {
    id: 'T4-01',
    tier: 'Tier 4: Abstract Equivalence',
    text: 'The earth moves but the energy is its mass multiplied by velocity of light.',
    expectedSignature: '[GRAB: The earth] -> [FLOW: moves] -> [STOP-RESET] -> [FLOW: but] -> [GRAB: the energy] -> [FLOW: is] -> [GRAB: its mass] -> [FLOW: multiplied by] -> [GRAB: velocity of light.] -> [STOP-RESET]',
    focus: 'Pivot hinge ("but") + balance-scale equivalence + compressed constant',
  },
  {
    id: 'T5-01',
    tier: 'Tier 5: Unbounded Stream (Boundary Test)',
    text: 'a heavy branch hangs over the path the wind blows hard the wood snaps',
    expectedSignature: '[GRAB: a heavy branch] -> [FLOW: hangs over] -> [GRAB: the path] -> [STOP-RESET] -> [GRAB: the wind] -> [FLOW: blows hard] -> [STOP-RESET] -> [GRAB: the wood] -> [FLOW: snaps] -> [STOP-RESET]',
    focus: 'Unpunctuated stream testing innate STOP resets every 1-2 Grabs',
  },
  {
    id: 'T6-01',
    tier: 'Tier 6: Scene-Scoped Grouping',
    text: 'Inside the quiet valley, mist covers the river while distant bells ring.',
    expectedSignature: '[GRAB: Inside the quiet valley,] -> [GRAB: mist] -> [FLOW: covers] -> [GRAB: the river] -> [FLOW: while] -> [GRAB: distant bells] -> [FLOW: ring.] -> [STOP-RESET]',
    focus: 'Opens with spatial Scene container holding two simultaneous Flows',
  },
  {
    id: 'T7-03',
    tier: 'Tier 7: Implied Anchor & Metaphor',
    text: 'My blood stream catches the images of the time and place I am in.',
    expectedSignature: '[GRAB: My blood stream] -> [FLOW: catches] -> [GRAB: the images] -> [FLOW: of] -> [GRAB: the time and place I am in.] -> [STOP-RESET]',
    focus: '2014 pattern1sentence benchmark: somatic anchor capturing perceptual Scene',
  },
];

const SYSTEM_PROMPT = `
You are a cognitive linguistics engine analyzing sentences purely through animal cognition traits: Spot [Grab], Flow, and Cognitive Stop [Reset].
Ignore all traditional grammar (nouns, verbs, syntax) and computer science tokens.

Rules:
1. Break the input sentence into an ordered sequence of segments from start to stop.
2. Classify each segment as:
   - "GRAB": A static observational anchor, Scene container, object, state, sub-anchor, or compressed constant held in working memory.
   - "FLOW": A directional vector, kinetic movement, state transformation, pivot/hinge, equivalence lock, or scaling force.
3. Indicate if a cognitive "stopResetAfter": true occurs immediately after a segment (where working memory closes a completed trajectory and resets).
4. Classify the overall sentence into one Pattern Category (e.g., "Kinetic Arc", "State-Change Arc", "Multi-Pulse Pivot", "Equivalence Balance", "Scene-Scoped Flow", "Somatic Metaphor").

Return ONLY valid JSON matching this exact schema:
{
  "patternCategory": "string",
  "cognitiveSummary": "string",
  "sequence": [
    {
      "id": 1,
      "text": "exact phrase from sentence",
      "type": "GRAB" | "FLOW",
      "subType": "string",
      "stopResetAfter": false,
      "cognitionNote": "brief explanation of what the mind does here"
    }
  ]
}
`;

function parseCSVLine(line) {
  const result = [];
  let current = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    if (char === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (char === ',' && !inQuotes) {
      result.push(current.trim());
      current = '';
    } else {
      current += char;
    }
  }
  result.push(current.trim());
  return result;
}

const DEFAULT_OLLAMA_URL = 'http://192.168.20.50:11434';
const DEFAULT_OLLAMA_MODEL = 'gemma4:latest';

function extractJsonPayload(rawContent) {
  let cleaned = String(rawContent || '').trim();
  cleaned = cleaned.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
  const fenceMatch = cleaned.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch) {
    cleaned = fenceMatch[1].trim();
  }
  try {
    return JSON.parse(cleaned);
  } catch (firstErr) {
    const firstBrace = cleaned.indexOf('{');
    const lastBrace = cleaned.lastIndexOf('}');
    if (firstBrace !== -1 && lastBrace > firstBrace) {
      return JSON.parse(cleaned.slice(firstBrace, lastBrace + 1));
    }
    throw firstErr;
  }
}

function loadLlmConfig() {
  try {
    const saved = localStorage.getItem('spot_flow_llm_cfg_v1');
    if (saved) return JSON.parse(saved);
  } catch {
    // ignore storage errors
  }
  return {};
}

export default function SpotFlowEmpiricalLab() {
  const initialLlmCfg = loadLlmConfig();
  const [llmProvider, setLlmProvider] = useState(initialLlmCfg.llmProvider || 'ollama');
  const [ollamaUrl, setOllamaUrl] = useState(initialLlmCfg.ollamaUrl || DEFAULT_OLLAMA_URL);
  const [ollamaModel, setOllamaModel] = useState(initialLlmCfg.ollamaModel || DEFAULT_OLLAMA_MODEL);
  const [ollamaModels, setOllamaModels] = useState([]);
  const [ollamaThink, setOllamaThink] = useState(Boolean(initialLlmCfg.ollamaThink));
  const [ollamaStatus, setOllamaStatus] = useState({ state: 'idle', text: 'Not checked yet' });

  const [apiKey, setApiKey] = useState('');
  const [volunteerId, setVolunteerId] = useState('SUBJ-001');
  const [backgroundGroup, setBackgroundGroup] = useState('Non-Linguist');

  const [stimulusBank, setStimulusBank] = useState(DEFAULT_STIMULUS_BANK);
  const [selectedStimulusIdx, setSelectedStimulusIdx] = useState(0);
  const [customSentence, setCustomSentence] = useState(DEFAULT_STIMULUS_BANK[0].text);
  const [stimulusTier, setStimulusTier] = useState(DEFAULT_STIMULUS_BANK[0].tier);
  const [csvStatus, setCsvStatus] = useState('Built-in 7-Tier Sampler (7 items)');

  const [stage, setStage] = useState('IDLE');
  const [tokens, setTokens] = useState([]);
  const [reactionTimeMs, setReactionTimeMs] = useState(0);
  const startTimeRef = useRef(null);
  const fileInputRef = useRef(null);

  const [loadingAI, setLoadingAI] = useState(false);
  const [aiError, setAiError] = useState(null);
  const [aiResult, setAiResult] = useState(null);
  const [alignmentScore, setAlignmentScore] = useState(null);
  const [discrepancyReason, setDiscrepancyReason] = useState('Full Resonance');
  const [volunteerNotes, setVolunteerNotes] = useState('');

  const [trials, setTrials] = useState(() => {
    const saved = localStorage.getItem('spot_flow_empirical_v3');
    return saved ? JSON.parse(saved) : [];
  });

  useEffect(() => {
    localStorage.setItem('spot_flow_empirical_v3', JSON.stringify(trials));
  }, [trials]);

  useEffect(() => {
    try {
      localStorage.setItem(
        'spot_flow_llm_cfg_v1',
        JSON.stringify({ llmProvider, ollamaUrl, ollamaModel, ollamaThink })
      );
    } catch {
      // ignore storage errors
    }
  }, [llmProvider, ollamaUrl, ollamaModel, ollamaThink]);

  const fetchOllamaModels = async (targetUrl = ollamaUrl) => {
    const cleanUrl = targetUrl.trim().replace(/\/+$/, '');
    if (!cleanUrl) {
      setOllamaStatus({ state: 'error', text: 'Enter an Ollama server URL first.' });
      return;
    }

    const useDevProxy = Boolean(import.meta.env?.DEV);
    const endpoint = useDevProxy
      ? `/api/ollama/tags?baseUrl=${encodeURIComponent(cleanUrl)}`
      : `${cleanUrl}/api/tags`;

    setOllamaStatus({ state: 'loading', text: `Checking ${cleanUrl}...` });
    const t0 = performance.now();

    try {
      const res = await fetch(endpoint, {
        method: 'GET',
        headers: useDevProxy ? { 'x-ollama-url': cleanUrl } : {},
      });
      const elapsed = Math.round(performance.now() - t0);
      const text = await res.text();
      let data = null;
      try {
        data = JSON.parse(text);
      } catch {
        data = null;
      }

      if (!res.ok) {
        const errMsg = data?.error?.message || data?.error || text.slice(0, 180) || `HTTP ${res.status}`;
        const code = data?.error?.code ? ` (${data.error.code})` : '';
        setOllamaStatus({ state: 'error', text: `Unreachable${code}: ${errMsg}` });
        return;
      }

      const names = (data?.models || []).map((m) => m.name).filter(Boolean);
      setOllamaModels(names);
      if (names.length > 0 && !names.includes(ollamaModel)) {
        const preferred = names.find((n) => n.startsWith('gemma4')) || names[0];
        setOllamaModel(preferred);
      }
      setOllamaStatus({
        state: 'ok',
        text:
          names.length > 0
            ? `Connected · ${names.length} model${names.length === 1 ? '' : 's'} (${elapsed} ms)`
            : `Connected (${elapsed} ms) · No models pulled yet`,
      });
    } catch (err) {
      setOllamaStatus({
        state: 'error',
        text: `Connection failed: ${err?.message || String(err)}`,
      });
    }
  };

  useEffect(() => {
    if (llmProvider === 'ollama') {
      fetchOllamaModels(ollamaUrl);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [llmProvider]);

  const handleSelectPreset = (idx, bank = stimulusBank) => {
    if (idx < 0 || idx >= bank.length) return;
    setSelectedStimulusIdx(idx);
    setCustomSentence(bank[idx].text);
    setStimulusTier(bank[idx].tier || 'Custom Tier');
    setStage('IDLE');
    setAiResult(null);
    setAiError(null);
  };

  const handleCsvUpload = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
      const content = e.target?.result;
      if (typeof content !== 'string') return;

      const lines = content.split(/\r?\n/).filter((l) => l.trim().length > 0);
      if (lines.length < 2) {
        setCsvStatus('CSV Error: File appears empty.');
        return;
      }

      const headers = parseCSVLine(lines[0]).map((h) => h.toLowerCase());
      const idIdx = headers.findIndex((h) => h.includes('id'));
      const tierIdx = headers.findIndex((h) => h.includes('tier'));
      const textIdx = headers.findIndex((h) => h.includes('text') || h.includes('sentence'));
      const sigIdx = headers.findIndex((h) => h.includes('signature'));
      const focusIdx = headers.findIndex((h) => h.includes('focus') || h.includes('mechanism'));

      if (textIdx === -1) {
        setCsvStatus('CSV Error: Missing "StimulusText" or "Sentence" column.');
        return;
      }

      const loaded = [];
      for (let r = 1; r < lines.length; r++) {
        const cols = parseCSVLine(lines[r]);
        const textVal = cols[textIdx];
        if (!textVal) continue;
        loaded.push({
          id: idIdx !== -1 && cols[idIdx] ? cols[idIdx] : `ROW-${r}`,
          tier: tierIdx !== -1 && cols[tierIdx] ? cols[tierIdx] : 'Imported CSV',
          text: textVal,
          expectedSignature: sigIdx !== -1 ? cols[sigIdx] : '',
          focus: focusIdx !== -1 ? cols[focusIdx] : '',
        });
      }

      if (loaded.length > 0) {
        setStimulusBank(loaded);
        setCsvStatus(`Loaded ${loaded.length} items from ${file.name}`);
        handleSelectPreset(0, loaded);
      }
    };
    reader.readAsText(file);
    event.target.value = '';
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
    setAiError(null);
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
        const nextTag = t.tag === 'NONE' ? 'GRAB' : t.tag === 'GRAB' ? 'FLOW' : 'NONE';
        return { ...t, tag: nextTag };
      })
    );
  };

  const toggleResetBoundary = (idx) => {
    if (stage !== 'STAGE1_BLIND') return;
    setTokens((prev) =>
      prev.map((t) => (t.index === idx ? { ...t, resetAfter: !t.resetAfter } : t))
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

  const buildErrorHints = (diag) => {
    const hints = [];
    const code = (diag.errorCode || '').toUpperCase();
    const msg = (diag.message || '').toLowerCase();
    const isOllama = diag.provider === 'ollama';

    if (diag.httpStatus === 401 || code === 'INVALID_API_KEY') {
      hints.push('OpenAI rejected the API key. Double-check that it is an active OpenAI key (starts with "sk-") with no extra spaces.');
    } else if (diag.httpStatus === 429) {
      hints.push('Rate limit or quota exceeded on your OpenAI account. Check billing/credits or wait before retrying.');
    } else if (diag.httpStatus === 404) {
      hints.push(
        isOllama
          ? `Model "${diag.model}" was not found on Ollama. Click "↻ Refresh Models" or run "ollama pull ${diag.model}" on the server.`
          : 'Model or endpoint was not found. Confirm your OpenAI account has access to "gpt-4o-mini".'
      );
    } else if (diag.httpStatus === 400) {
      hints.push('The LLM server rejected the request payload (400 Bad Request). Inspect the raw details below.');
    } else if (code === 'ENOTFOUND' || code === 'EAI_AGAIN') {
      hints.push(
        isOllama
          ? `DNS lookup failed for ${diag.endpoint}. Verify the Ollama host IP address.`
          : 'DNS lookup failed for api.openai.com. Check your internet connection, VPN, or DNS settings.'
      );
    } else if (code === 'ECONNREFUSED' || code === 'ECONNRESET' || code === 'EHOSTUNREACH') {
      hints.push(
        isOllama
          ? `Could not connect to Ollama at ${diag.endpoint}. Ensure Ollama is running on the HP Omen with OLLAMA_HOST=0.0.0.0:11434, port 11434 is allowed in Windows Firewall, and VPN allows LAN traffic.`
          : 'Connection to api.openai.com was refused or reset—often caused by a VPN, firewall, or corporate proxy.'
      );
    } else if (code === 'ETIMEDOUT' || diag.httpStatus === 504) {
      hints.push(
        isOllama
          ? 'Timed out waiting for Ollama. Large models (e.g. 35B) can take 20–40s to load into GPU VRAM on the first call, or thinking mode may be taking long—try Fast JSON Mode or retry now that it is warming up.'
          : 'The request timed out waiting for OpenAI. Check network latency or VPN routing and retry.'
      );
    } else if (
      code.includes('CERT') ||
      code.includes('TLS') ||
      code.includes('SSL') ||
      msg.includes('certificate')
    ) {
      hints.push('TLS/SSL certificate verification failed. A VPN, antivirus HTTPS scanner, or corporate proxy may be intercepting traffic.');
    } else if (diag.category === 'NETWORK_ERROR') {
      if (diag.browserOnline === false) {
        hints.push('Your browser reports it is offline (navigator.onLine = false).');
      } else {
        hints.push(
          isOllama
            ? 'Browser fetch failed before receiving an HTTP response. Check that Vite dev server is running (npm run dev) and Ollama is reachable on your LAN.'
            : 'Browser fetch failed before receiving an HTTP response. Common causes: VPN/proxy blocking api.openai.com, Firefox Enhanced Tracking Protection / ad-blocker, CORS block, or the local Vite dev server stopped running.'
        );
        hints.push(
          'Open Browser DevTools → Network tab (F12) to inspect the exact failed request status or blocked reason.'
        );
      }
    }
    return hints;
  };

  const runAIComparison = async (tokensSnapshot = tokens) => {
    const useDevProxy = Boolean(import.meta.env?.DEV);
    const isOllama = llmProvider === 'ollama';
    const cleanOllamaUrl = ollamaUrl.trim().replace(/\/+$/, '');
    const modelName = isOllama ? ollamaModel.trim() || DEFAULT_OLLAMA_MODEL : 'gpt-4o-mini';
    const endpoint = isOllama
      ? useDevProxy
        ? '/api/ollama/chat'
        : `${cleanOllamaUrl}/api/chat`
      : useDevProxy
      ? '/api/openai/chat/completions'
      : 'https://api.openai.com/v1/chat/completions';
    const displayEndpoint = isOllama ? `${cleanOllamaUrl}/api/chat` : 'https://api.openai.com/v1/chat/completions';

    const keyWarnings = [];

    if (isOllama) {
      if (!cleanOllamaUrl) {
        setAiError({
          category: 'VALIDATION_ERROR',
          provider: 'ollama',
          title: 'Missing Ollama Server URL',
          message: 'Enter your Ollama server URL above (e.g. http://192.168.20.50:11434) and click Retry.',
          endpoint: displayEndpoint,
          model: modelName,
          hints: [],
        });
        return;
      }
    } else {
      const trimmedKey = apiKey.trim();
      if (!trimmedKey) {
        setAiError({
          category: 'INFO',
          provider: 'openai',
          title: 'API Key Not Provided',
          message:
            'Stage 1 human data is locked and ready to save. Paste an OpenAI API key above (or switch Backend to Ollama) and click Retry.',
          endpoint: displayEndpoint,
          model: modelName,
          hints: [],
        });
        return;
      }

      if (/[^\x21-\x7E]/.test(trimmedKey)) {
        setAiError({
          category: 'VALIDATION_ERROR',
          provider: 'openai',
          title: 'Invalid Characters in API Key',
          message:
            'The API key contains whitespace, newlines, or non-ASCII characters, which causes browser fetch() to reject the Authorization header.',
          endpoint: displayEndpoint,
          model: modelName,
          hints: ['Re-copy your OpenAI API key cleanly without spaces or line breaks.'],
        });
        return;
      }

      if (trimmedKey.startsWith('sk-ant-')) {
        keyWarnings.push('This looks like an Anthropic (Claude) key ("sk-ant-..."), but OpenAI mode calls OpenAI\'s Chat Completions API.');
      } else if (trimmedKey.startsWith('AIza')) {
        keyWarnings.push('This looks like a Google Gemini key ("AIza..."), but OpenAI mode calls OpenAI\'s Chat Completions API.');
      }
    }

    setLoadingAI(true);
    setAiError(null);
    const requestStart = performance.now();

    try {
      const headers = { 'Content-Type': 'application/json' };
      let payload;

      if (isOllama) {
        if (useDevProxy) headers['x-ollama-url'] = cleanOllamaUrl;
        payload = {
          model: modelName,
          stream: false,
          format: 'json',
          think: ollamaThink,
          options: { temperature: 0.1 },
          messages: [
            { role: 'system', content: SYSTEM_PROMPT },
            { role: 'user', content: `Analyze this sentence: "${customSentence.trim()}"` },
          ],
        };
      } else {
        headers.Authorization = `Bearer ${apiKey.trim()}`;
        payload = {
          model: modelName,
          temperature: 0.1,
          response_format: { type: 'json_object' },
          messages: [
            { role: 'system', content: SYSTEM_PROMPT },
            { role: 'user', content: `Analyze this sentence: "${customSentence.trim()}"` },
          ],
        };
      }

      const response = await fetch(endpoint, {
        method: 'POST',
        headers,
        body: JSON.stringify(payload),
      });

      const durationMs = Math.round(performance.now() - requestStart);
      const rawText = await response.text();
      let parsedBody = null;
      try {
        parsedBody = JSON.parse(rawText);
      } catch {
        parsedBody = null;
      }

      if (!response.ok) {
        const isProxyFailure = Boolean(parsedBody?.proxyError);
        const errObj =
          parsedBody?.error && typeof parsedBody.error === 'object'
            ? parsedBody.error
            : { message: typeof parsedBody?.error === 'string' ? parsedBody.error : '' };
        const diag = {
          category: isProxyFailure ? 'PROXY_ERROR' : 'HTTP_ERROR',
          provider: llmProvider,
          title: isProxyFailure
            ? `Upstream Network Failure (${errObj.code || `HTTP ${response.status}`})`
            : `${isOllama ? 'Ollama' : 'OpenAI'} API Error (HTTP ${response.status} ${response.statusText || ''})`.trim(),
          message:
            errObj.message ||
            (typeof parsedBody?.message === 'string' ? parsedBody.message : '') ||
            rawText.slice(0, 300) ||
            `Request failed with HTTP status ${response.status}`,
          httpStatus: response.status,
          httpStatusText: response.statusText || '',
          endpoint: parsedBody?.upstreamUrl || displayEndpoint,
          viaLocalProxy: useDevProxy,
          model: modelName,
          errorCode: errObj.code || null,
          errorType: errObj.type || errObj.name || null,
          syscall: errObj.syscall || null,
          hostname: errObj.hostname || null,
          requestId: response.headers.get('x-request-id') || null,
          retryAfter: response.headers.get('retry-after') || null,
          durationMs,
          browserOnline: typeof navigator !== 'undefined' ? navigator.onLine : undefined,
          rawDetails: parsedBody ? JSON.stringify(parsedBody, null, 2) : rawText || '(empty response body)',
        };
        diag.hints = [...keyWarnings, ...buildErrorHints(diag)];
        setAiError(diag);
        return;
      }

      const rawModelOutput = isOllama
        ? parsedBody?.message?.content
        : parsedBody?.choices?.[0]?.message?.content;

      if (!rawModelOutput) {
        setAiError({
          category: 'PARSE_ERROR',
          provider: llmProvider,
          title: 'Unexpected API Response Format',
          message: isOllama
            ? 'Received HTTP 200 from Ollama, but response did not include message.content.'
            : 'Received HTTP 200 from OpenAI, but response did not include choices[0].message.content.',
          httpStatus: response.status,
          endpoint: displayEndpoint,
          viaLocalProxy: useDevProxy,
          model: modelName,
          durationMs,
          hints: ['Inspect the raw response payload below.'],
          rawDetails: parsedBody ? JSON.stringify(parsedBody, null, 2) : rawText,
        });
        return;
      }

      let parsed;
      try {
        parsed = extractJsonPayload(rawModelOutput);
        if (!parsed || !Array.isArray(parsed.sequence)) {
          throw new Error('Parsed JSON is missing a "sequence" array.');
        }
      } catch (jsonErr) {
        setAiError({
          category: 'PARSE_ERROR',
          provider: llmProvider,
          title: 'Failed to Parse Model JSON Output',
          message: jsonErr.message,
          httpStatus: response.status,
          endpoint: displayEndpoint,
          viaLocalProxy: useDevProxy,
          model: modelName,
          durationMs,
          hints: ['The model returned malformed or non-schema JSON. Click Retry or try another model.'],
          rawDetails: rawModelOutput,
        });
        return;
      }

      setAiResult({
        ...parsed,
        _meta: {
          provider: llmProvider,
          model: modelName,
          durationMs,
        },
      });
      const score = computeAlignment(tokensSnapshot, parsed.sequence || []);
      setAlignmentScore(score);
    } catch (err) {
      const durationMs = Math.round(performance.now() - requestStart);
      const diag = {
        category: 'NETWORK_ERROR',
        provider: llmProvider,
        title: `Browser Network Error (${err?.name || 'Error'})`,
        message: err?.message || String(err),
        endpoint: displayEndpoint,
        viaLocalProxy: useDevProxy,
        model: modelName,
        errorType: err?.name || 'Error',
        errorCode: err?.code || null,
        durationMs,
        browserOnline: typeof navigator !== 'undefined' ? navigator.onLine : undefined,
        rawDetails: JSON.stringify(
          {
            name: err?.name,
            message: err?.message,
            stack: err?.stack,
            endpoint: displayEndpoint,
            viaLocalProxy: useDevProxy,
            navigatorOnline: typeof navigator !== 'undefined' ? navigator.onLine : undefined,
            userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : undefined,
          },
          null,
          2
        ),
      };
      diag.hints = [...keyWarnings, ...buildErrorHints(diag)];
      setAiError(diag);
    } finally {
      setLoadingAI(false);
    }
  };

  const lockStage1AndRevealAI = async () => {
    const elapsed = Math.round(performance.now() - startTimeRef.current);
    setReactionTimeMs(elapsed);
    setStage('STAGE2_COMPARE');
    await runAIComparison(tokens);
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

  const saveEmpiricalTrial = (advanceNext = false) => {
    const activeItem = stimulusBank[selectedStimulusIdx];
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
      stimulusId: activeItem?.id || 'CUSTOM',
      stimulusTier,
      sentence: customSentence.trim(),
      reactionTimeMs,
      maxGrabsPerPulse: maxGrabs,
      stopResetCount: stopCount,
      humanSignature: humanSig,
      llmModel: aiResult?._meta ? `${aiResult._meta.provider}/${aiResult._meta.model}` : 'N/A',
      aiCategory: aiResult?.patternCategory || 'N/A',
      aiSignature: aiSig,
      humanAiAlignmentPct: alignmentScore !== null ? alignmentScore : 'N/A',
      discrepancyReason,
      volunteerNotes: volunteerNotes.trim(),
    };

    setTrials([record, ...trials]);

    if (advanceNext && selectedStimulusIdx + 1 < stimulusBank.length) {
      handleSelectPreset(selectedStimulusIdx + 1);
    } else {
      setStage('IDLE');
      setAiResult(null);
    }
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
        'StimulusID',
        'StimulusTier',
        'Sentence',
        'ReactionTime_ms',
        'MaxGrabsPerPulse',
        'StopResetCount',
        'HumanPulseSignature',
        'LLM_Model',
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
        `"${t.stimulusId}"`,
        `"${t.stimulusTier}"`,
        `"${t.sentence.replace(/"/g, '""')}"`,
        t.reactionTimeMs,
        t.maxGrabsPerPulse,
        t.stopResetCount,
        `"${t.humanSignature.replace(/"/g, '""')}"`,
        `"${t.llmModel || 'N/A'}"`,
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
      ? Math.round(trials.reduce((acc, t) => acc + t.reactionTimeMs, 0) / trials.length)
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
      ? (trials.reduce((acc, t) => acc + t.maxGrabsPerPulse, 0) / trials.length).toFixed(1)
      : '0.0';

  const currentItem = stimulusBank[selectedStimulusIdx];

  return (
    <div style={styles.container}>
      <header style={styles.header}>
        <div>
          <h1 style={{ margin: 0, fontSize: '22px' }}>
            Spot [Grab] & Flow — 7-Tier Blind Psycholinguistic Lab
          </h1>
          <p style={styles.subtitle}>
            Empirical Protocol: Blind Human Segmentation → LLM Alignment & Working-Memory Reset Metrics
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
            <span style={styles.kpiLabel}>Human-AI</span>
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
              <option value="Non-Linguist">Group A: Non-Linguist / General</option>
              <option value="Linguist-CS">Group B: Linguistics / CS Trained</option>
            </select>
          </div>
          <div>
            <label style={styles.label}>Stage 2 LLM Backend</label>
            <select
              value={llmProvider}
              onChange={(e) => setLlmProvider(e.target.value)}
              style={styles.input}
            >
              <option value="ollama">Ollama (Local / HP Omen LAN — No Key)</option>
              <option value="openai">OpenAI API (gpt-4o-mini)</option>
            </select>
          </div>
        </div>

        <div style={styles.llmBar}>
          {llmProvider === 'ollama' ? (
            <>
              <div style={styles.grid3}>
                <div>
                  <label style={styles.label}>Ollama Server URL</label>
                  <input
                    type="text"
                    placeholder="http://192.168.20.50:11434"
                    value={ollamaUrl}
                    onChange={(e) => setOllamaUrl(e.target.value)}
                    style={styles.input}
                  />
                </div>
                <div>
                  <label style={styles.label}>Ollama Model</label>
                  {ollamaModels.length > 0 ? (
                    <select
                      value={ollamaModel}
                      onChange={(e) => setOllamaModel(e.target.value)}
                      style={styles.input}
                    >
                      {ollamaModels.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="text"
                      value={ollamaModel}
                      onChange={(e) => setOllamaModel(e.target.value)}
                      placeholder="gemma4:latest"
                      style={styles.input}
                    />
                  )}
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'flex-end' }}>
                  <button
                    onClick={() => fetchOllamaModels(ollamaUrl)}
                    disabled={ollamaStatus.state === 'loading'}
                    style={styles.secondaryBtn}
                  >
                    {ollamaStatus.state === 'loading' ? 'Checking...' : '↻ Test & Refresh Models'}
                  </button>
                </div>
              </div>
              <div style={{ ...styles.rowBetween, marginTop: '8px', marginBottom: 0 }}>
                <span
                  style={{
                    fontSize: '12px',
                    fontWeight: '600',
                    color:
                      ollamaStatus.state === 'ok'
                        ? '#15803d'
                        : ollamaStatus.state === 'error'
                        ? '#b91c1c'
                        : '#475569',
                  }}
                >
                  {ollamaStatus.state === 'ok'
                    ? '● '
                    : ollamaStatus.state === 'error'
                    ? '▲ '
                    : '○ '}
                  {ollamaStatus.text}
                </span>
                <label style={{ fontSize: '12px', color: '#334155', display: 'flex', alignItems: 'center', gap: '6px', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={!ollamaThink}
                    onChange={(e) => setOllamaThink(!e.target.checked)}
                  />
                  Fast JSON Mode (disable thinking tokens)
                </label>
              </div>
            </>
          ) : (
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
          )}
        </div>

        <div style={styles.csvBar}>
          <div>
            <span style={styles.label}>Stimulus Bank ({stimulusBank.length} items)</span>
            <span style={styles.metaText}>{csvStatus}</span>
          </div>
          <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv"
              onChange={handleCsvUpload}
              style={{ display: 'none' }}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              style={styles.secondaryBtn}
            >
              📂 Upload 35-Sentence CSV
            </button>
            <button
              onClick={() => handleSelectPreset(selectedStimulusIdx - 1)}
              disabled={selectedStimulusIdx <= 0}
              style={styles.navBtn}
            >
              ← Prev
            </button>
            <span style={{ fontSize: '12px', fontWeight: '700' }}>
              {selectedStimulusIdx + 1} / {stimulusBank.length}
            </span>
            <button
              onClick={() => handleSelectPreset(selectedStimulusIdx + 1)}
              disabled={selectedStimulusIdx >= stimulusBank.length - 1}
              style={styles.navBtn}
            >
              Next →
            </button>
          </div>
        </div>

        <div style={{ marginTop: '10px' }}>
          <div style={styles.presetRow}>
            {stimulusBank.map((item, idx) => (
              <button
                key={`${item.id}-${idx}`}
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
          <div style={{ marginTop: '8px', fontSize: '12px', color: '#475569' }}>
            Active Tier: <strong>{stimulusTier}</strong>
          </div>
          <input
            type="text"
            value={customSentence}
            onChange={(e) => {
              setCustomSentence(e.target.value);
              setStimulusTier('Custom Stimulus');
            }}
            style={{ ...styles.input, marginTop: '6px', fontWeight: '500' }}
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
                ? 'STAGE 1: BLIND HUMAN TAGGING (AI & BASELINE LOCKED)'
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
                  Click a word/phrase once for <span style={styles.inlineGrab}>SPOT [GRAB]</span> (an anchor, Scene container, or object your mind locks onto and holds steady).
                </li>
                <li>
                  Click twice for <span style={styles.inlineFlow}>FLOW</span> (movement, directional pull, or state shift).
                </li>
                <li>
                  Click the <strong>|</strong> divider between words to mark a <span style={styles.inlineStop}>STOP [RESET]</span> where the trajectory resolves and your mind clears.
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
              🔒 Lock Human Annotation & Reveal Stage 2 Comparison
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
                Token-Level AI Alignment: <strong>{alignmentScore}%</strong>
              </span>
            )}
          </div>

          <div style={styles.compareBox}>
            <div style={styles.compareLabel}>Human Blind Pulse Signature:</div>
            <div style={styles.signatureText}>{formatHumanSignature(tokens)}</div>
          </div>

          {currentItem?.expectedSignature && (
            <div style={{ ...styles.compareBox, background: '#f0fdf4' }}>
              <div style={styles.compareLabel}>
                Benchmark Baseline Prediction ({currentItem.id} — {currentItem.focus}):
              </div>
              <div style={styles.signatureText}>{currentItem.expectedSignature}</div>
            </div>
          )}

          {loadingAI && (
            <p style={styles.metaText}>
              Querying {llmProvider === 'ollama' ? `Ollama (${ollamaModel})` : 'OpenAI (gpt-4o-mini)'} cognitive decomposition...
            </p>
          )}
          {aiError && (
            <div
              style={
                aiError.category === 'INFO' ? styles.infoBox : styles.errorPanel
              }
            >
              <div style={styles.rowBetween}>
                <strong style={aiError.category === 'INFO' ? styles.infoTitle : styles.errorTitle}>
                  {aiError.title}
                </strong>
                <button
                  onClick={() => runAIComparison(tokens)}
                  disabled={loadingAI}
                  style={styles.retryBtn}
                >
                  ↻ Retry AI Comparison
                </button>
              </div>
              <div style={styles.errorMessage}>{aiError.message}</div>

              {aiError.category !== 'INFO' && (
                <div style={styles.errorMetaGrid}>
                  <span>
                    <strong>Endpoint:</strong> {aiError.endpoint}
                    {aiError.viaLocalProxy ? ' (via Vite dev proxy)' : ' (direct browser fetch)'}
                  </span>
                  <span>
                    <strong>Model:</strong> {aiError.model}
                  </span>
                  {aiError.httpStatus && (
                    <span>
                      <strong>HTTP Status:</strong> {aiError.httpStatus} {aiError.httpStatusText}
                    </span>
                  )}
                  {aiError.errorCode && (
                    <span>
                      <strong>Error Code:</strong> {aiError.errorCode}
                    </span>
                  )}
                  {aiError.errorType && (
                    <span>
                      <strong>Error Type:</strong> {aiError.errorType}
                    </span>
                  )}
                  {aiError.syscall && (
                    <span>
                      <strong>Syscall:</strong> {aiError.syscall}
                      {aiError.hostname ? ` (${aiError.hostname})` : ''}
                    </span>
                  )}
                  {aiError.requestId && (
                    <span>
                      <strong>Request ID:</strong> {aiError.requestId}
                    </span>
                  )}
                  {aiError.retryAfter && (
                    <span>
                      <strong>Retry-After:</strong> {aiError.retryAfter}s
                    </span>
                  )}
                  {typeof aiError.durationMs === 'number' && (
                    <span>
                      <strong>Elapsed:</strong> {aiError.durationMs} ms
                    </span>
                  )}
                  {typeof aiError.browserOnline === 'boolean' && (
                    <span>
                      <strong>Browser Online:</strong> {aiError.browserOnline ? 'Yes' : 'No'}
                    </span>
                  )}
                </div>
              )}

              {aiError.hints?.length > 0 && (
                <ul style={styles.errorHints}>
                  {aiError.hints.map((hint, i) => (
                    <li key={i}>{hint}</li>
                  ))}
                </ul>
              )}

              {aiError.rawDetails && (
                <details style={{ marginTop: '8px' }}>
                  <summary style={styles.errorSummary}>Technical Details (Raw Diagnostic Payload)</summary>
                  <pre style={styles.errorPre}>{aiError.rawDetails}</pre>
                </details>
              )}
            </div>
          )}

          {aiResult && (
            <div style={{ ...styles.compareBox, background: '#f8fafc' }}>
              <div style={styles.compareLabel}>
                LLM Cognitive Pulse ({aiResult.patternCategory}
                {aiResult._meta
                  ? ` · ${aiResult._meta.provider}/${aiResult._meta.model} · ${aiResult._meta.durationMs} ms`
                  : ''}
                ):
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
                <option value="Full Resonance">Full Resonance (Human & Baseline Match)</option>
                <option value="Compression Difference">
                  Compression Difference (Merged vs. Split Grab)
                </option>
                <option value="Reset Boundary Shift">
                  Reset Boundary Shift (Different STOP placement)
                </option>
                <option value="Scene Scope Difference">
                  Scene Scope Difference (Container vs. Direct Grab)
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
                placeholder="e.g., Volunteer grouped Scene container as single Grab..."
                value={volunteerNotes}
                onChange={(e) => setVolunteerNotes(e.target.value)}
                style={styles.input}
              />
            </div>
          </div>

          <div style={{ display: 'flex', gap: '10px', marginTop: '14px', flexWrap: 'wrap' }}>
            <button onClick={() => saveEmpiricalTrial(false)} style={styles.confirmBtn}>
              ✓ Commit Trial
            </button>
            {selectedStimulusIdx + 1 < stimulusBank.length && (
              <button onClick={() => saveEmpiricalTrial(true)} style={styles.lockBtn}>
                ✓ Commit & Load Next Stimulus ({stimulusBank[selectedStimulusIdx + 1].id}) →
              </button>
            )}
          </div>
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
            No trials recorded yet. Upload `spot_flow_35_stimulus_bank.csv` or run a built-in tier above.
          </p>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={styles.table}>
              <thead>
                <tr>
                  <th style={styles.th}>#</th>
                  <th style={styles.th}>Subject</th>
                  <th style={styles.th}>ID / Tier</th>
                  <th style={styles.th}>RT (ms)</th>
                  <th style={styles.th}>Max Grabs</th>
                  <th style={styles.th}>Match</th>
                  <th style={styles.th}>Classification</th>
                </tr>
              </thead>
              <tbody>
                {trials.map((t) => (
                  <tr key={t.trialId}>
                    <td style={styles.td}>{t.trialId}</td>
                    <td style={styles.td}>
                      <strong>{t.volunteerId}</strong>
                      <br />
                      <small>{t.backgroundGroup}</small>
                    </td>
                    <td style={styles.td}>
                      <strong>{t.stimulusId}</strong> · {t.stimulusTier}
                    </td>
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
  container: { maxWidth: '1140px', margin: '0 auto', padding: '20px', fontFamily: 'system-ui, sans-serif', color: '#0f172a' },
  header: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px', borderBottom: '2px solid #cbd5e1', paddingBottom: '16px', marginBottom: '20px' },
  subtitle: { color: '#475569', margin: '4px 0 0 0', fontSize: '14px' },
  kpiBar: { display: 'flex', gap: '10px' },
  kpiBox: { background: '#f1f5f9', border: '1px solid #cbd5e1', borderRadius: '6px', padding: '8px 12px', display: 'flex', flexDirection: 'column', alignItems: 'center', minWidth: '75px' },
  kpiLabel: { fontSize: '11px', color: '#64748b', textTransform: 'uppercase' },
  card: { background: '#fff', border: '1px solid #cbd5e1', borderRadius: '8px', padding: '18px', marginBottom: '18px', boxShadow: '0 1px 2px rgba(0,0,0,0.04)' },
  grid3: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px' },
  grid2: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '12px', marginTop: '14px' },
  csvBar: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px', marginTop: '14px', padding: '10px 12px', background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '6px' },
  llmBar: { marginTop: '12px', padding: '12px', background: '#f8fafc', border: '1px solid #cbd5e1', borderRadius: '6px' },
  rowBetween: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', flexWrap: 'wrap', gap: '8px' },
  label: { display: 'block', fontSize: '12px', fontWeight: '700', color: '#334155', marginBottom: '4px' },
  input: { width: '100%', padding: '8px 10px', borderRadius: '6px', border: '1px solid #94a3b8', fontSize: '14px', boxSizing: 'border-box' },
  presetRow: { display: 'flex', gap: '5px', flexWrap: 'wrap', maxHeight: '95px', overflowY: 'auto', padding: '2px 0' },
  presetBtn: { padding: '4px 8px', borderRadius: '4px', border: '1px solid #cbd5e1', background: '#f8fafc', cursor: 'pointer', fontSize: '11px', fontWeight: '600' },
  presetBtnActive: { padding: '4px 8px', borderRadius: '4px', border: '1px solid #0f172a', background: '#0f172a', color: '#fff', cursor: 'pointer', fontSize: '11px', fontWeight: '600' },
  navBtn: { padding: '6px 10px', borderRadius: '5px', border: '1px solid #cbd5e1', background: '#fff', cursor: 'pointer', fontSize: '12px', fontWeight: '600' },
  primaryBtn: { marginTop: '14px', background: '#0f172a', color: '#fff', border: 'none', padding: '10px 18px', borderRadius: '6px', fontWeight: '600', cursor: 'pointer' },
  lockBtn: { marginTop: '14px', background: '#2563eb', color: '#fff', border: 'none', padding: '10px 18px', borderRadius: '6px', fontWeight: '700', cursor: 'pointer' },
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
  errorPanel: { background: '#fef2f2', border: '1px solid #fecaca', borderLeft: '4px solid #dc2626', borderRadius: '6px', padding: '12px 14px', marginBottom: '12px', fontSize: '13px', color: '#7f1d1d' },
  infoBox: { background: '#f8fafc', border: '1px solid #cbd5e1', borderLeft: '4px solid #64748b', borderRadius: '6px', padding: '12px 14px', marginBottom: '12px', fontSize: '13px', color: '#334155' },
  errorTitle: { color: '#991b1b', fontSize: '14px' },
  infoTitle: { color: '#1e293b', fontSize: '14px' },
  errorMessage: { marginTop: '4px', lineHeight: '1.45', fontWeight: '500' },
  errorMetaGrid: { display: 'flex', flexWrap: 'wrap', gap: '6px 14px', marginTop: '10px', padding: '8px 10px', background: '#fff', border: '1px solid #fee2e2', borderRadius: '4px', fontSize: '12px', color: '#475569' },
  errorHints: { margin: '10px 0 0 18px', padding: 0, lineHeight: '1.5', color: '#7f1d1d' },
  errorSummary: { cursor: 'pointer', fontSize: '12px', fontWeight: '700', color: '#991b1b' },
  errorPre: { marginTop: '6px', padding: '10px', background: '#1e293b', color: '#e2e8f0', borderRadius: '4px', fontSize: '11px', overflowX: 'auto', maxHeight: '220px', whiteSpace: 'pre-wrap', wordBreak: 'break-word' },
  retryBtn: { background: '#fff', color: '#0f172a', border: '1px solid #cbd5e1', padding: '5px 10px', borderRadius: '5px', fontWeight: '600', cursor: 'pointer', fontSize: '12px' },
  metaText: { fontSize: '13px', color: '#64748b' },
  table: { width: '100%', borderCollapse: 'collapse', fontSize: '13px', marginTop: '8px' },
  th: { textAlign: 'left', padding: '8px', borderBottom: '2px solid #cbd5e1', background: '#f8fafc' },
  td: { padding: '8px', borderBottom: '1px solid #e2e8f0' },
};
