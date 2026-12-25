"""Tests for official MCP 2.x server and all 3 registered RAG tools."""

from __future__ import annotations

from app.main import AppContainer
from app.mcp_server.server import RagMcpToolkit, build_mcp_server
from app.schemas import IngestDocumentRequest


async def test_mcp_server_registers_all_three_tools(app_container: AppContainer) -> None:
    toolkit = RagMcpToolkit(
        repository=app_container.repository,
        embedder=app_container.embedder,
    )
    server = build_mcp_server(toolkit)
    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {"search_docs", "get_document_chunk", "ingest_status"}


async def test_mcp_toolkit_executes_search_chunk_and_status(app_container: AppContainer) -> None:
    ingested = await app_container.ingestion.ingest(
        IngestDocumentRequest(
            source_key="mcp_doc.md",
            title="MCP Server",
            content="# Tools\nExpose search_docs and get_document_chunk over stdio transport.",
        )
    )
    toolkit = RagMcpToolkit(
        repository=app_container.repository,
        embedder=app_container.embedder,
    )

    search_res = await toolkit.search_docs("stdio search_docs", top_k=3, mode="hybrid")
    assert len(search_res["hits"]) == 1
    chunk_id = str(search_res["hits"][0]["chunk_id"])

    chunk_res = await toolkit.get_document_chunk(chunk_id)
    assert chunk_res["found"] is True
    assert chunk_res["source_key"] == "mcp_doc.md"

    missing = await toolkit.get_document_chunk("nonexistent-chunk")
    assert missing["found"] is False

    status_res = await toolkit.ingest_status(document_id=ingested.document_id)
    assert status_res["total_documents"] == 1
    assert status_res["documents"][0]["source_key"] == "mcp_doc.md"


async def test_mcp_server_call_tool_executes_through_protocol(app_container: AppContainer) -> None:
    await app_container.ingestion.ingest(
        IngestDocumentRequest(
            source_key="protocol_doc.md",
            title="MCP Call Tool",
            content="# Protocol\nValidate real MCPServer.call_tool dispatch for search_docs.",
        )
    )
    toolkit = RagMcpToolkit(
        repository=app_container.repository,
        embedder=app_container.embedder,
    )
    server = build_mcp_server(toolkit)

    search_result = await server.call_tool(
        "search_docs",
        {"query": "MCPServer call_tool dispatch", "top_k": 3, "mode": "hybrid"},
    )
    assert "protocol_doc.md" in str(search_result)

    status_result = await server.call_tool("ingest_status", {})
    assert "protocol_doc.md" in str(status_result)
