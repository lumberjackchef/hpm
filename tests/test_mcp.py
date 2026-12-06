"""Tests for the MCP server handlers."""

from unittest.mock import ANY, patch

import numpy as np
import pytest

from hpm import config


@pytest.fixture
def mcp_server():
    """Import and return the MCP server module (lazy import for isolation)."""
    from hpm_mcp_server import (
        handle_memory_find,
        handle_memory_save,
        handle_memory_capture,
        TOOL_DEFINITIONS,
    )
    return {
        "find": handle_memory_find,
        "save": handle_memory_save,
        "capture": handle_memory_capture,
        "tools": TOOL_DEFINITIONS,
    }


@pytest.fixture
def vector():
    """Embedding stand-in, so no handler test loads the ONNX model.

    fastembed caches into /tmp/fastembed_cache and fetches from HuggingFace on a
    cold machine, so a real embed_text is both slow and an outbound request.
    """
    return np.zeros(config.EMBEDDING_DIM, dtype=np.float32)


class TestToolDefinitions:
    def test_tools_are_defined(self, mcp_server):
        """Tool definitions contain the expected tools."""
        names = [t["name"] for t in mcp_server["tools"]]
        assert "memory-find" in names
        assert "memory-save" in names
        assert "memory-capture" in names

    def test_tool_has_descriptions(self, mcp_server):
        """Each tool has a non-empty description."""
        for t in mcp_server["tools"]:
            assert t.get("description")


class TestMemoryFind:
    def test_returns_dont_know_on_empty(self, mcp_server, vector):
        """handle_memory_find returns 'I don't know' when no results found."""
        with (
            patch("hpm_mcp_server.embed.embed_text", return_value=vector),
            patch("hpm_mcp_server.db_module.query_hybrid", return_value=[]),
        ):
            result = mcp_server["find"]("test query")
        assert "don't know" in result.lower()


class TestMemorySave:
    def test_returns_id_on_success(self, mcp_server, vector):
        """handle_memory_save returns the saved memory ID."""
        fake_id = "abc-123"
        with (
            patch("hpm_mcp_server.embed.embed_text", return_value=vector),
            patch("hpm_mcp_server.db_module.insert_memory", return_value=fake_id),
        ):
            result = mcp_server["save"]("some fact")
        assert fake_id in result


class TestMemoryCapture:
    def test_summarizes_then_stores_the_summary(self, mcp_server, vector):
        """handle_memory_capture summarizes once, then stores the summary.

        The handler summarizes before it stores, and summarize_turn resolves the
        configured provider — so an unstubbed test needs a live vendor
        credential. The summarizer is stubbed at the seam the handler calls, and
        the provider call behind it raises: if the stub ever stops aiming, the
        test fails loudly instead of dialing out from a machine that has a key.
        """
        fake_id = "captured-456"
        raw_turn = "user: how are turns captured?\nassistant: the sidecar polls state.db"
        summary = "- The sidecar polls the Hermes state.db for new turns"

        with (
            patch("hpm_mcp_server.summarize.summarize_turn", return_value=summary) as summarize,
            patch(
                "hpm.summarize.llm.complete",
                side_effect=AssertionError(
                    "live LLM call: summarize_turn was not stubbed at the seam "
                    "handle_memory_capture uses"
                ),
            ),
            patch("hpm_mcp_server.embed.embed_text", return_value=vector) as embed_text,
            patch("hpm_mcp_server.daily.append_to_daily_log") as trail,
            patch("hpm_mcp_server.db_module.insert_memory", return_value=fake_id) as insert,
        ):
            result = mcp_server["capture"](raw_turn)

        summarize.assert_called_once_with(raw_turn)
        embed_text.assert_called_once_with(summary)
        insert.assert_called_once_with(
            ANY, content=summary, embedding=vector, source=config.SOURCE, tags=None,
        )
        trail.assert_called_once()
        assert trail.call_args.kwargs["content"] == summary
        assert fake_id in result
