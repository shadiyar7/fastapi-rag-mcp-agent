# Server-Sent Events (SSE) vs SignalR and WebSockets

## Why Prefer SSE for LLM Token Streaming
LLM completion streams are strictly server-to-client after the initial HTTP POST request. Server-Sent Events (`text/event-stream`) ride directly over standard HTTP/1.1 or HTTP/2, integrate naturally with bearer auth headers and API gateways, and require no protocol upgrade. Always set `Cache-Control: no-cache` and `X-Accel-Buffering: no`, and avoid buffering middleware such as Starlette `BaseHTTPMiddleware` that delays flushed chunks.

## When Bidirectional SignalR or WebSockets Fit Better
Choose SignalR or raw WebSockets when the client must continuously push interactive frames (collaborative editing, live voice control, multiplexed subscriptions). Support reconnection recovery via `Last-Event-ID` on SSE endpoints so transient mobile disconnects resume cleanly from the last acknowledged sequence number.
