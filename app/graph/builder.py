"""LangGraph StateGraph assembly and thread management for Talent Market Scout."""

from __future__ import annotations

import uuid
from functools import partial
from typing import Any, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.graph.nodes import (
    analyze_market_node,
    assess_clarity_node,
    clarification_node,
    collect_search_results_node,
    expand_search_node,
    generate_market_brief_node,
    intake_node,
    prepare_search_node,
    search_agent_node,
    search_plan_approval_node,
    search_planning_node,
)
from app.graph.routing import (
    route_clarity,
    route_search_expansion,
    route_search_plan_approval,
)
from app.graph.state import AgentState
from app.llm.provider_manager import get_llm_with_failover
from app.services.jobs_provider import JobsProvider
from app.services.orchestrator import build_configured_providers
from app.tools.jobs_tools import create_search_jobs_tool


def create_thread_config(thread_id: Optional[str] = None) -> dict[str, dict[str, str]]:
    """Build a LangGraph runnable config with a unique or explicit thread ID.

    Args:
        thread_id: Optional existing thread ID for resuming a checkpointed execution.
            When omitted, a new UUID4 string is generated.

    Returns:
        Config dictionary in the shape `{"configurable": {"thread_id": ...}}`.
    """
    resolved_id = thread_id.strip() if thread_id and thread_id.strip() else str(uuid.uuid4())
    return {"configurable": {"thread_id": resolved_id}}


def _tool_agent_node(
    state: AgentState,
    *,
    llm: Optional[BaseChatModel] = None,
    tools: Sequence[BaseTool] = (),
) -> dict[str, Any]:
    """Invoke the tool-bound LLM on state['messages'] and append its response."""
    model = llm if llm is not None else get_llm_with_failover()
    bound_llm = model.bind_tools(list(tools))

    messages = list(state.get("messages") or [])
    new_messages: list[Any] = []
    if not messages:
        prompt = (
            f"Clarified hiring request: role={state.get('role')}, "
            f"location={state.get('location')}, seniority={state.get('seniority')}."
        )
        initial_human_msg = HumanMessage(content=prompt)
        messages = [initial_human_msg]
        new_messages.append(initial_human_msg)

    response = bound_llm.invoke(messages)
    new_messages.append(response)
    return {"messages": new_messages}


def build_graph(
    *,
    llm: Optional[BaseChatModel] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    tools: Optional[Sequence[BaseTool]] = None,
) -> CompiledStateGraph:
    """Construct and compile the Talent Market Scout StateGraph.

    Phase 1 flow (tools=None):
        START -> intake -> assess_clarity -> route_clarity
            - "clarify"  -> clarify (interrupt) -> assess_clarity
            - "continue" -> END

    Tool-ready flow (when tools are provided):
        - "continue" -> agent (bound tools) -> tools_condition
            - "tools" -> ToolNode -> agent
            - END     -> END

    Args:
        llm: Optional BaseChatModel injected into nodes.
            Defaults to the environment-configured Gemini Flash model.
        checkpointer: Optional LangGraph checkpointer. Defaults to MemorySaver().
        tools: Optional sequence of LangChain tools to enable the ToolNode loop.

    Returns:
        A compiled StateGraph ready for invoke() and Command(resume=...).
    """
    saver = checkpointer if checkpointer is not None else MemorySaver()

    builder = StateGraph(AgentState)

    builder.add_node("intake", partial(intake_node, llm=llm))
    builder.add_node("assess_clarity", partial(assess_clarity_node, llm=llm))
    builder.add_node("clarify", clarification_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")
    builder.add_edge("clarify", "assess_clarity")

    if tools:
        tool_list = list(tools)
        builder.add_node("agent", partial(_tool_agent_node, llm=llm, tools=tool_list))
        builder.add_node("tools", ToolNode(tool_list))
        builder.add_conditional_edges(
            "assess_clarity",
            route_clarity,
            {
                "clarify": "clarify",
                "continue": "agent",
            },
        )
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
    else:
        builder.add_conditional_edges(
            "assess_clarity",
            route_clarity,
            {
                "clarify": "clarify",
                "continue": END,
            },
        )

    return builder.compile(checkpointer=saver)


def build_scout_graph(
    *,
    llm: Optional[BaseChatModel] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    providers: Optional[dict[str, JobsProvider]] = None,
    require_plan_approval: bool = True,
) -> CompiledStateGraph:
    """Build the full Talent Market Scout workflow with tool-calling and conditional expansion.

    Flow:
        START -> intake -> assess_clarity -> route_clarity
            - "clarify"  -> clarify (interrupt) -> assess_clarity
            - "continue" -> plan_search -> [approve_search_plan] -> prepare_search
                         -> search_agent -> tools_condition -> tools (ToolNode)
                         -> collect_search_results -> route_search_expansion
                         - "expand_search" -> expand_search -> search_agent
                         - "analyze" -> analyze_market -> generate_market_brief -> END
    """
    saver = checkpointer if checkpointer is not None else MemorySaver()
    builder = StateGraph(AgentState)

    tool_providers = providers if providers is not None else build_configured_providers()[0]
    search_jobs_tool = create_search_jobs_tool(tool_providers)
    tool_list = [search_jobs_tool]

    builder.add_node("intake", partial(intake_node, llm=llm))
    builder.add_node("assess_clarity", partial(assess_clarity_node, llm=llm))
    builder.add_node("clarify", clarification_node)
    builder.add_node("plan_search", partial(search_planning_node, llm=llm))
    if require_plan_approval:
        builder.add_node("approve_search_plan", search_plan_approval_node)
    builder.add_node("prepare_search", partial(prepare_search_node, providers=providers))
    builder.add_node(
        "search_agent",
        partial(search_agent_node, llm=llm, tools=tool_list),
    )
    builder.add_node("tools", ToolNode(tool_list))
    builder.add_node(
        "collect_search_results",
        partial(collect_search_results_node, providers=providers),
    )
    builder.add_node("expand_search", partial(expand_search_node, providers=providers))
    builder.add_node("analyze_market", partial(analyze_market_node, llm=llm))
    builder.add_node("generate_market_brief", partial(generate_market_brief_node, llm=llm))

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")
    builder.add_edge("clarify", "assess_clarity")
    builder.add_conditional_edges(
        "assess_clarity",
        route_clarity,
        {
            "clarify": "clarify",
            "continue": "plan_search",
        },
    )
    if require_plan_approval:
        builder.add_edge("plan_search", "approve_search_plan")
        builder.add_conditional_edges(
            "approve_search_plan",
            route_search_plan_approval,
            {
                "execute": "prepare_search",
                "reapprove": "approve_search_plan",
                "reject": END,
            },
        )
    else:
        builder.add_edge("plan_search", "prepare_search")

    builder.add_edge("prepare_search", "search_agent")
    builder.add_conditional_edges(
        "search_agent",
        tools_condition,
        {
            "tools": "tools",
            END: "collect_search_results",
        },
    )
    builder.add_edge("tools", "collect_search_results")
    builder.add_conditional_edges(
        "collect_search_results",
        route_search_expansion,
        {
            "expand_search": "expand_search",
            "analyze": "analyze_market",
        },
    )
    builder.add_edge("expand_search", "search_agent")
    builder.add_edge("analyze_market", "generate_market_brief")
    builder.add_edge("generate_market_brief", END)

    return builder.compile(checkpointer=saver)
