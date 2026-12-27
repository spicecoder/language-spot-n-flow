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

function openaiDiagnosticProxy() {
  return {
    name: 'openai-diagnostic-proxy',
    configureServer(server) {
      server.middlewares.use('/api/openai/chat/completions', async (req, res) => {
        if (req.method !== 'POST') {
          res.statusCode = 405;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ proxyError: true, error: { message: 'Method not allowed; use POST.' } }));
          return;
        }

        const startedAt = Date.now();
        let rawBody = '';
        try {
          for await (const chunk of req) {
            rawBody += chunk.toString('utf8');
          }
        } catch (readErr) {
          res.statusCode = 400;
          res.setHeader('Content-Type', 'application/json');
          res.end(
            JSON.stringify({
              proxyError: true,
              stage: 'request_read',
              upstreamUrl: OPENAI_ENDPOINT,
              durationMs: Date.now() - startedAt,
              error: { message: readErr.message, causeChain: extractErrorChain(readErr) },
            })
          );
          return;
        }

        const authHeader = req.headers.authorization || '';
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 30000);

        try {
          const upstreamRes = await fetch(OPENAI_ENDPOINT, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Authorization: authHeader,
            },
            body: rawBody,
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
          res.end(text);
        } catch (err) {
          clearTimeout(timeoutId);
          const chain = extractErrorChain(err);
          const rootCause = chain[chain.length - 1] || chain[0];
          const isTimeout = err.name === 'AbortError';

          res.statusCode = isTimeout ? 504 : 502;
          res.setHeader('Content-Type', 'application/json');
          res.end(
            JSON.stringify({
              proxyError: true,
              stage: 'upstream_fetch',
              upstreamUrl: OPENAI_ENDPOINT,
              durationMs: Date.now() - startedAt,
              error: {
                name: err.name || 'Error',
                message: isTimeout
                  ? 'Upstream request to OpenAI timed out after 30 seconds.'
                  : rootCause?.message || err.message || 'Upstream network failure',
                code: rootCause?.code || err.code || (isTimeout ? 'ETIMEDOUT' : null),
                errno: rootCause?.errno ?? err.errno ?? null,
                syscall: rootCause?.syscall || null,
                hostname: rootCause?.hostname || null,
                address: rootCause?.address || null,
                port: rootCause?.port ?? null,
                causeChain: chain,
              },
            })
          );
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), openaiDiagnosticProxy()],
});
