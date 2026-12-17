"""Genie sub-agent tools calling the Databricks Genie Agent Mode REST API over SSE."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import httpx
from databricks.sdk import WorkspaceClient
from databricks_agentkit import workspace_client
from langchain_core.tools import tool
from langgraph.config import get_stream_writer


# @lru_cache(maxsize=1)
# def _cached_workspace_client() -> WorkspaceClient:
#     """Cache the Databricks WorkspaceClient so auth is not re-resolved per tool call."""
#     return workspace_client()


def _extract_text(parts: Any) -> str:
    """Extract concatenated text from Genie response content/summary blocks."""
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for part in parts:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
    return "\n".join(texts).strip()


def _emit_custom(event: dict[str, Any]) -> None:
    """Emit a custom stream event if running inside a LangGraph stream context."""
    writer = get_stream_writer()
    if writer is not None:
        writer(event)


async def _query_genie_agent(
    *,
    space_id: str,
    agent_label: str,
    question: str,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Call Databricks Genie Agent Mode (/responses SSE) and stream intermediate steps."""
    # client = _cached_workspace_client()
    client = workspace_client()
    host = client.config.host.rstrip("/")
    url = f"{host}/api/2.0/genie/agents/{space_id}/responses"
    headers = {
        **client.config.authenticate(),
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": question}],
            }
        ]
    }
    if conversation_id:
        payload["conversation_id"] = conversation_id

    reasoning_steps: list[str] = []
    sql_results: list[str] = []
    answer = ""
    resolved_conversation_id = conversation_id
    deep_link = ""

    current_event = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(480.0, connect=30.0)) as http_client:
        async with http_client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                return {
                    "agent": agent_label,
                    "space_id": space_id,
                    "conversation_id": resolved_conversation_id,
                    "deep_link": f"{host}/genie/rooms/{space_id}",
                    "reasoning_steps": reasoning_steps,
                    "sql_results": sql_results,
                    "answer": f"Genie API error ({resp.status_code}): {body}",
                }

            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line:
                    current_event = ""
                    continue
                if line.startswith("event:"):
                    current_event = line[len("event:") :].strip()
                    continue
                if not line.startswith("data:"):
                    continue

                raw_data = line[len("data:") :].strip()
                if not raw_data or raw_data == "[DONE]":
                    continue

                try:
                    data = json.loads(raw_data)
                except json.JSONDecodeError:
                    continue

                event_type = current_event or data.get("type", "")

                # Capture conversation_id / deep_link from response lifecycle events if provided.
                resp_obj = data.get("response") if isinstance(data.get("response"), dict) else data
                if isinstance(resp_obj, dict):
                    if not resolved_conversation_id and resp_obj.get("conversation_id"):
                        resolved_conversation_id = resp_obj["conversation_id"]
                    if not deep_link and resp_obj.get("deep_link"):
                        deep_link = resp_obj["deep_link"]

                if event_type == "response.output_item.done":
                    item = data.get("item")
                    if not isinstance(item, dict):
                        continue
                    item_type = item.get("type")

                    if item_type == "reasoning":
                        text = _extract_text(item.get("summary") or item.get("content") or item.get("text"))
                        if text:
                            reasoning_steps.append(text)
                            _emit_custom(
                                {
                                    "type": "genie.reasoning",
                                    "agent": agent_label,
                                    "space_id": space_id,
                                    "text": text,
                                }
                            )
                    elif item_type == "function_call":
                        _emit_custom(
                            {
                                "type": "genie.sql",
                                "agent": agent_label,
                                "space_id": space_id,
                                "name": item.get("name", ""),
                                "arguments": item.get("arguments", ""),
                            }
                        )
                    elif item_type == "function_call_output":
                        output = item.get("output", "")
                        if isinstance(output, (dict, list)):
                            output_str = json.dumps(output)
                        else:
                            output_str = str(output)
                        sql_results.append(output_str)
                        _emit_custom(
                            {
                                "type": "genie.sql_result",
                                "agent": agent_label,
                                "space_id": space_id,
                                "output": output_str,
                            }
                        )
                    elif item_type == "message":
                        text = _extract_text(item.get("content") or item.get("text"))
                        if text:
                            answer = text
                            _emit_custom(
                                {
                                    "type": "genie.answer",
                                    "agent": agent_label,
                                    "space_id": space_id,
                                    "text": text,
                                }
                            )

    if not deep_link:
        deep_link = (
            f"{host}/genie/rooms/{space_id}/chats/{resolved_conversation_id}"
            if resolved_conversation_id
            else f"{host}/genie/rooms/{space_id}"
        )

    return {
        "agent": agent_label,
        "space_id": space_id,
        "conversation_id": resolved_conversation_id,
        "deep_link": deep_link,
        "reasoning_steps": reasoning_steps,
        "sql_results": sql_results,
        "answer": answer,
    }


@tool
async def ask_inventory_returns_genie(
    question: str, conversation_id: str | None = None
) -> dict[str, Any]:
    """Query Genie_Retail_Inventory_and_Returns_Analysis in Agent Mode (multi-step reasoning).

    Covers warehouse stock levels, stockout risks, return root causes, reverse logistics,
    and carrier delivery methods across inventory, warehouse, ship_mode, reason, item,
    date_dim, and store/web/catalog returns.
    Optionally pass conversation_id for follow-up questions.
    """
    return await _query_genie_agent(
        space_id="01f1a7939970198d9dbe38a20c8bd2ad",
        agent_label="Genie_Retail_Inventory_and_Returns_Analysis",
        question=question,
        conversation_id=conversation_id,
    )


@tool
async def ask_revenue_performance_genie(
    question: str, conversation_id: str | None = None
) -> dict[str, Any]:
    """Query Genie_Revenue_Performance in Agent Mode (multi-step reasoning).

    Covers cross-channel revenue comparisons (store, web, catalog), sales volume,
    product brand/category performance, and promotional campaign uplift across
    store_sales, web_sales, catalog_sales, item, promotion, and date_dim.
    Optionally pass conversation_id for follow-up questions.
    """
    return await _query_genie_agent(
        space_id="01f1a79305dc17c8b19d64ac1321839c",
        agent_label="Genie_Revenue_Performance",
        question=question,
        conversation_id=conversation_id,
    )


@tool
async def ask_customer_habits_genie(
    question: str, conversation_id: str | None = None
) -> dict[str, Any]:
    """Query Genie_Customer_Habits in Agent Mode (multi-step reasoning).

    Covers customer segmentation, income brackets, demographic profiles, geographic
    demand (state/city), unique customers, average spend per customer, and buying
    patterns across web and physical stores.
    Optionally pass conversation_id for follow-up questions.
    """
    return await _query_genie_agent(
        space_id="01f1a7934d3b17909c263c21f1ea7ae1",
        agent_label="Genie_Customer_Habits",
        question=question,
        conversation_id=conversation_id,
    )
