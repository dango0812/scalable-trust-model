// Start the gateway:
//
//   TRUSTMODEL_URL=http://127.0.0.1:8000 PORT=3000 node examples/server/node/server.mjs
//   curl -s localhost:3000/ask -d '{"question": "대통령의 임기는 몇 년인가요?"}'
//
// Environment: TRUSTMODEL_URL (where `trustmodel serve` listens), TRUSTMODEL_TOKEN (its
// bearer token, if it has one), PORT (0 for any free port), HOST, TIMEOUT_MS.

import { createGateway } from "./gateway.mjs";

const server = createGateway({
  upstream: process.env.TRUSTMODEL_URL || undefined,
  token: process.env.TRUSTMODEL_TOKEN || undefined,
  timeoutMs: Number(process.env.TIMEOUT_MS) || undefined,
});

server.listen(Number(process.env.PORT ?? 3000), process.env.HOST ?? "127.0.0.1", () => {
  const { address, port } = server.address();
  // One line when it listens, as `trustmodel serve` prints: a supervisor can wait for it.
  console.log(JSON.stringify({ url: `http://${address}:${port}` }));
});

for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => server.close(() => process.exit(0)));
}
