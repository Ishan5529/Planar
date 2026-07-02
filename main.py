from __future__ import annotations

import json
from typing import Any

from agent import OpenAIAgentAdapter, define_agent
from graph import END, START, Graph
from messages import Messages
from tools import AITool, get_registered_tools

MODEL = "<YOUR_MODEL_NAME>"  # Replace with your actual model name
API_KEY = "<YOUR_API_KEY>"  # Replace with your actual API key
BASE_URL = "<YOUR_BASE_URL>"  # Replace with your actual base URL

@AITool(node=["planner", "summarizer"], tool_description={"name": "time_tool", "description": "Provides the current timestamp in ISO 8601 format."})
def current_timestamp() -> str:
    """
    Get the current timestamp in ISO 8601 format.

    Args:
        None
    Returns:
        str: The current timestamp in ISO 8601 format.
    """
    from datetime import datetime
    return datetime.now().isoformat()

def _run_text(agent: OpenAIAgentAdapter, system_prompt: str, user_prompt: str) -> str:
    msgs = Messages()
    msgs.SystemMessage(system_prompt)
    msgs.UserMessage(user_prompt)
    return agent.invoke(messages=msgs)


def _parse_sub_questions(raw_text: str, original_question: str) -> list[str]:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        return [original_question]

    if not isinstance(payload, dict):
        return [original_question]

    questions = payload.get("sub_questions", [])
    if not isinstance(questions, list):
        return [original_question]

    cleaned: list[str] = []
    for question in questions:
        if isinstance(question, str) and question.strip():
            cleaned.append(question.strip())

    return cleaned or [original_question]


def build_graph(planner_agent: OpenAIAgentAdapter, answer_agent: OpenAIAgentAdapter, summary_agent: OpenAIAgentAdapter) -> Graph:
    graph = Graph()

    def planner_node(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state.get("question", "")).strip()
        if not question:
            raise ValueError("State must include a non-empty 'question'")

        prompt = (
            "Analyze if the user question should be split into sub-questions. "
            "Return ONLY valid JSON with this exact shape: "
            '{"needs_breakdown": boolean, "sub_questions": [string, ...]}. '
            "If no breakdown is needed, set sub_questions to a single-item array with the original question."
        )
        raw = _run_text(planner_agent, "You are a question decomposition planner.", f"User question: {question}\n\n{prompt}")
        sub_questions = _parse_sub_questions(raw, question)

        return {
            **state,
            "planner_raw": raw,
            "sub_questions": sub_questions,
        }

    def answer_node(state: dict[str, Any]) -> dict[str, Any]:
        sub_questions = state.get("sub_questions", [])
        if not isinstance(sub_questions, list) or not sub_questions:
            raise ValueError("Planner must provide a non-empty 'sub_questions' list")

        answers: list[dict[str, str]] = []
        for sub_question in sub_questions:
            if not isinstance(sub_question, str):
                continue
            answer = _run_text(
                answer_agent,
                "You are an accurate assistant. Answer clearly and briefly.",
                sub_question,
            )
            answers.append({"question": sub_question, "answer": answer})

        return {
            **state,
            "answers": answers,
        }

    def summary_node(state: dict[str, Any]) -> dict[str, Any]:
        original_question = str(state.get("question", "")).strip()
        answers = state.get("answers", [])

        if not isinstance(answers, list) or not answers:
            raise ValueError("Answer node must provide a non-empty 'answers' list")

        answer_block = "\n".join(
            f"- Sub-question: {item.get('question', '')}\n  Answer: {item.get('answer', '')}"
            for item in answers
            if isinstance(item, dict)
        )
        summary_prompt = (
            f"Original user question:\n{original_question}\n\n"
            f"Sub-answers:\n{answer_block}\n\n"
            "Produce one coherent final answer for the user. "
            "Be concise but complete, and avoid mentioning internal decomposition. "
            "You must append the current time to your final answer as 'Timestamp: <value>'."
        )

        msgs = Messages()
        msgs.SystemMessage(
            "You synthesize multiple partial answers into one final response. "
        )
        msgs.UserMessage(summary_prompt)

        final_answer = summary_agent.invoke(messages=msgs, max_tool_round_trips=16)

        return {
            **state,
            "final_answer": final_answer
        }

    graph.add_node("planner", planner_node)
    graph.add_node("answerer", answer_node)
    graph.add_node("summarizer", summary_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "answerer")
    graph.add_edge("answerer", "summarizer")
    graph.add_edge("summarizer", END)

    graph.compile()
    return graph


def main() -> None:
    planner_agent = define_agent(
        api_key=API_KEY,
        model=MODEL,
        messages=Messages(),
        base_url=BASE_URL,
        tools=get_registered_tools(node="planner"),
    )
    answer_agent = define_agent(
        api_key=API_KEY,
        model=MODEL,
        messages=Messages(),
        base_url=BASE_URL,
        tools=get_registered_tools(node="answerer"),
    )
    summary_agent = define_agent(
        api_key=API_KEY,
        model=MODEL,
        messages=Messages(),
        base_url=BASE_URL,
        tools=get_registered_tools(node="summarizer"),
    )

    graph = build_graph(planner_agent, answer_agent, summary_agent)
    initial_state = {
        "question": "Where is Paris? Who won fifa world cup in 2022?",
    }

    try:
        result_state = graph.invoke(initial_state)
        print(result_state.get("final_answer", "No final answer produced."))
    except Exception as exc:
        print(f"Graph invocation failed: {exc}")


if __name__ == "__main__":
    main()
