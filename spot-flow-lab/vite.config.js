import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const OPENAI_ENDPOINT = 'https://api.openai.com/v1/chat/completions';

function extractErrorChain(err) {
  const chain = [];
  let cur = err;
  let depth = 0;
  while (cur && depth < 5) {
    chain.push({
      name: cur.name || 'Error',
      message: cur.message || String(cur),
      code: cur.code || null,
      errno: cur.errno ?? null,
      syscall: cur.syscall || null,
      hostname: cur.hostname || null,
      address: cur.address || null,
      port: cur.port ?? null,
    });
    cur = cur.cause;
    depth += 1;
  }
  return chain;
}

function sendJson(res, statusCode, payload) {
  res.statusCode = statusCode;
  res.setHeader('Content-Type', 'application/json');
  res.end(JSON.stringify(payload));
}

function normalizeOllamaBaseUrl(rawUrl) {
  const trimmed = String(rawUrl || '').trim().replace(/\/+$/, '');
  if (!trimmed) {
    throw new Error('Missing Ollama server URL (e.g., http://192.168.20.50:11434).');
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`Invalid Ollama server URL: "${trimmed}"`);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported protocol "${parsed.protocol}". Use http:// or https://.`);
  }
  return `${parsed.origin}${parsed.pathname === '/' ? '' : parsed.pathname}`.replace(/\/+$/, '');
}

async function readRequestBody(req) {
  let rawBody = '';
  for await (const chunk of req) {
    rawBody += chunk.toString('utf8');
  }
  return rawBody;
}

async function forwardUpstream(res, { url, method, headers, body, timeoutMs, label }) {
  const startedAt = Date.now();
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const upstreamRes = await fetch(url, {
      method,
      headers,
      body,
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    const text = await upstreamRes.text();
    res.statusCode = upstreamRes.status;
    res.setHeader('Content-Type', upstreamRes.headers.get('content-type') || 'application/json');
    const reqId = upstreamRes.headers.get('x-request-id');
    if (reqId) res.setHeader('x-request-id', reqId);
    const retryAfter = upstreamRes.headers.get('retry-after');
    if (retryAfter) res.setHeader('retry-after', retryAfter);
    res.setHeader('x-proxy-duration-ms', String(Date.now() - startedAt));
    res.setHeader('x-upstream-url', url);
    res.end(text);
  } catch (err) {
    clearTimeout(timeoutId);
    const chain = extractErrorChain(err);
    const rootCause = chain[chain.length - 1] || chain[0];
    const isTimeout = err.name === 'AbortError';

    sendJson(res, isTimeout ? 504 : 502, {
      proxyError: true,
      stage: 'upstream_fetch',
      upstreamUrl: url,
      durationMs: Date.now() - startedAt,
      error: {
        name: err.name || 'Error',
        message: isTimeout
          ? `Upstream request to ${label} timed out after ${Math.round(timeoutMs / 1000)} seconds.`
          : rootCause?.message || err.message || `Upstream network failure reaching ${label}`,
        code: rootCause?.code || err.code || (isTimeout ? 'ETIMEDOUT' : null),
        errno: rootCause?.errno ?? err.errno ?? null,
        syscall: rootCause?.syscall || null,
        hostname: rootCause?.hostname || null,
        address: rootCause?.address || null,
        port: rootCause?.port ?? null,
        causeChain: chain,
      },
    });
  }
}

function llmDiagnosticProxy() {
  return {
    name: 'llm-diagnostic-proxy',
    configureServer(server) {
      server.middlewares.use('/api/openai/chat/completions', async (req, res) => {
        if (req.method !== 'POST') {
          sendJson(res, 405, { proxyError: true, error: { message: 'Method not allowed; use POST.' } });
          return;
        }
        try {
          const rawBody = await readRequestBody(req);
          await forwardUpstream(res, {
            url: OPENAI_ENDPOINT,
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Authorization: req.headers.authorization || '',
            },
            body: rawBody,
            timeoutMs: 45000,
            label: 'OpenAI',
          });
        } catch (readErr) {
          sendJson(res, 400, {
            proxyError: true,
            stage: 'request_read',
            upstreamUrl: OPENAI_ENDPOINT,
            error: { message: readErr.message, causeChain: extractErrorChain(readErr) },
          });
        }
      });

      server.middlewares.use('/api/ollama/tags', async (req, res) => {
        if (req.method !== 'GET') {
          sendJson(res, 405, { proxyError: true, error: { message: 'Method not allowed; use GET.' } });
          return;
        }
        let targetUrl;
        try {
          const reqUrl = new URL(req.url || '/', 'http://localhost');
          const rawBase = req.headers['x-ollama-url'] || reqUrl.searchParams.get('baseUrl') || '';
          targetUrl = `${normalizeOllamaBaseUrl(rawBase)}/api/tags`;
        } catch (urlErr) {
          sendJson(res, 400, { proxyError: true, error: { message: urlErr.message } });
          return;
        }
        await forwardUpstream(res, {
          url: targetUrl,
          method: 'GET',
          headers: { Accept: 'application/json' },
          timeoutMs: 10000,
          label: 'Ollama',
        });
      });

      server.middlewares.use('/api/ollama/chat', async (req, res) => {
        if (req.method !== 'POST') {
          sendJson(res, 405, { proxyError: true, error: { message: 'Method not allowed; use POST.' } });
          return;
        }
        let targetUrl;
        try {
          targetUrl = `${normalizeOllamaBaseUrl(req.headers['x-ollama-url'])}/api/chat`;
        } catch (urlErr) {
          sendJson(res, 400, { proxyError: true, error: { message: urlErr.message } });
          return;
        }
        try {
          const rawBody = await readRequestBody(req);
          await forwardUpstream(res, {
            url: targetUrl,
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: rawBody,
            timeoutMs: 180000,
            label: 'Ollama',
          });
        } catch (readErr) {
          sendJson(res, 400, {
            proxyError: true,
            stage: 'request_read',
            upstreamUrl: targetUrl,
            error: { message: readErr.message, causeChain: extractErrorChain(readErr) },
          });
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), llmDiagnosticProxy()],
});
