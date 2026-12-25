# Model Context Protocol (MCP) Tool Servers

## Architecture
The Model Context Protocol (MCP) standardizes how AI clients such as Claude Desktop, Cursor, and coding agents invoke external tools over `stdio` or streamable HTTP transports. An MCP server exposes typed JSON-schema tools so agents can inspect live systems safely instead of hallucinating outdated answers.

## SDK 2.x Server Design
With the official Python `mcp` 2.x SDK, servers instantiate `MCPServer` from `mcp.server.mcpserver` and decorate async handlers with `@server.tool()`. Exposing read-only tools like `search_docs`, `get_document_chunk`, and `ingest_status` lets agents ground answers in exact verifiable chunk provenance.
