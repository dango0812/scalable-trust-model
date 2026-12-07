// A Node gateway in front of `trustmodel serve`: the application server that browsers and
// apps talk to, which keeps the answering service private. No dependencies, Node 18 or later.
//
//   POST /ask      {"question": "...", "minTier"?: "primary", "sources"?: 4}
//                  -> {"answer", "abstained", "citations": [{"n", "sourceUri", "tier", "text"}], "seconds"}
//   GET  /healthz  -> 200 while the answering service is up, 503 while it is not
//
// `createGateway` returns a plain http.Server, so the handler can also be mounted in an
// existing application: copy `ask` and `shape` into an Express or Fastify route.

import http from "node:http";

const BODY_LIMIT = 16 * 1024; // a question, not a document

/** An error the client is told about, with the HTTP status that says whose it is. */
export class GatewayError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

/**
 * What a page needs to show an answer with its sources, from the service's record.
 * The record holds more (every passage with its scores, the prompt's length): keep
 * whatever your application shows or logs.
 */
export function shape(record) {
  const passages = new Map(record.retrieval.passages.map((passage) => [passage.n, passage]));
  return {
    answer: record.generation.output,
    abstained: record.answer.abstained,
    citations: record.answer.citations.map((citation) => ({
      n: citation.n,
      sourceUri: citation.source_uri,
      tier: citation.tier,
      text: passages.get(citation.n).text,
    })),
    seconds: record.seconds,
  };
}

/**
 * @param {object} [options]
 * @param {string} [options.upstream] where `trustmodel serve` listens
 * @param {string} [options.token] its bearer token, when it was started with TRUSTMODEL_TOKEN
 * @param {number} [options.timeoutMs] how long an answer may take
 */
export function createGateway({
  upstream = "http://127.0.0.1:8000",
  token,
  timeoutMs = 120_000,
} = {}) {
  const base = upstream.replace(/\/+$/, "");
  const headers = { "Content-Type": "application/json" };
  if (token) headers.Authorization = `Bearer ${token}`;

  /** One request to the answering service; its failures become statuses of the gateway. */
  async function call(path, body) {
    let reply;
    try {
      reply = await fetch(`${base}${path}`, {
        method: body === undefined ? "GET" : "POST",
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(timeoutMs),
      });
    } catch (error) {
      if (error?.name === "TimeoutError") {
        throw new GatewayError(504, "the answering service took too long");
      }
      throw new GatewayError(503, "the answering service is unreachable");
    }
    let document;
    try {
      document = await reply.json();
    } catch {
      throw new GatewayError(502, "the answering service sent no JSON");
    }
    if (reply.ok) return document;
    // 400: the client can correct the request, so it is told why. Everything else is for
    // whoever runs the gateway: the reason goes to the log, not to the client.
    if (reply.status === 400) throw new GatewayError(400, document.error);
    console.error(`answering service: ${reply.status} ${document.error}`);
    throw new GatewayError(reply.status === 502 ? 502 : 500, "the answering service failed");
  }

  async function ask(body) {
    if (typeof body?.question !== "string" || !body.question.trim()) {
      throw new GatewayError(400, "question must be text that is not empty");
    }
    const request = { question: body.question };
    if (body.minTier !== undefined) request.min_tier = body.minTier;
    if (body.sources !== undefined) request.sources = body.sources;
    return shape(await call("/answer", request));
  }

  async function read(request) {
    const chunks = [];
    let size = 0;
    for await (const chunk of request) {
      size += chunk.length;
      if (size > BODY_LIMIT) throw new GatewayError(413, `the body is over ${BODY_LIMIT} bytes`);
      chunks.push(chunk);
    }
    try {
      return JSON.parse(Buffer.concat(chunks).toString("utf8"));
    } catch {
      throw new GatewayError(400, "the body must be JSON");
    }
  }

  return http.createServer(async (request, response) => {
    const send = (status, document) => {
      const data = JSON.stringify(document);
      response.writeHead(status, {
        "Content-Type": "application/json; charset=utf-8",
        "Content-Length": Buffer.byteLength(data),
        // After a refused body the rest of the connection is not a request.
        ...(status === 413 ? { Connection: "close" } : {}),
      });
      response.end(data);
    };
    try {
      const { pathname } = new URL(request.url, "http://gateway");
      if (request.method === "GET" && pathname === "/healthz") {
        await call("/health");
        send(200, { status: "ok" });
      } else if (request.method === "POST" && pathname === "/ask") {
        send(200, await ask(await read(request)));
      } else {
        send(404, { error: "not found" });
      }
    } catch (error) {
      if (error instanceof GatewayError) {
        send(error.status, { error: error.message });
      } else {
        console.error(error);
        send(500, { error: "internal error" });
      }
    }
  });
}
