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
    execute_search_node,
    generate_market_brief_node,
    intake_node,
    search_planning_node,
)
from app.graph.routing import route_clarity
from app.graph.state import AgentState
from app.llm.gemini import get_gemini_llm
from app.services.jobs_provider import JobsProvider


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
    model = llm if llm is not None else get_gemini_llm()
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
) -> CompiledStateGraph:
    """Build the full Talent Market Scout workflow with search planning and execution.

    Flow:
        START -> intake -> assess_clarity -> route_clarity
            - "clarify"  -> clarify (interrupt) -> assess_clarity
            - "continue" -> plan_search -> execute_search -> END
    """
    saver = checkpointer if checkpointer is not None else MemorySaver()
    builder = StateGraph(AgentState)

    builder.add_node("intake", partial(intake_node, llm=llm))
    builder.add_node("assess_clarity", partial(assess_clarity_node, llm=llm))
    builder.add_node("clarify", clarification_node)
    builder.add_node("plan_search", partial(search_planning_node, llm=llm))
    builder.add_node("execute_search", partial(execute_search_node, providers=providers))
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
    builder.add_edge("plan_search", "execute_search")
    builder.add_edge("execute_search", "analyze_market")
    builder.add_edge("analyze_market", "generate_market_brief")
    builder.add_edge("generate_market_brief", END)

    return builder.compile(checkpointer=saver)
