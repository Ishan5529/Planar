from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

from tools import ToolRegistration, get_registered_tools


START = "__start__"
END = "__end__"


class Graph:
    """
    A class representing a graph with nodes and edges.

    Nodes represent agents.
    Edges represent connections between agents.

    Functions:
        add_node(node_id: str, agent: Any) -> None:
            Adds a node to the graph.
        add_edge(node1_id: str, node2_id: str) -> None:
            Adds an edge between two nodes in the graph.
        compile() -> None:
            Compiles the graph into a format suitable for processing. And updates the graph object to execute graph operations.
        invoke(messages) -> None:
            Invokes the graph operations based on the compiled structure.
    """
    def __init__(self):
        self.nodes: dict[str, Any] = {}
        self.edges: dict[str, set[str]] = {START: set(), END: set()}
        self.reverse_edges: dict[str, set[str]] = {START: set(), END: set()}
        self._is_compiled = False
        self._compiled_order: list[str] = []

    def add_node(self, node_id: str, agent: Any) -> None:
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("node_id must be a non-empty string")
        if node_id in (START, END):
            raise ValueError(f"{node_id} is reserved and cannot be used as a node id")
        if node_id in self.nodes:
            raise ValueError(f"Node '{node_id}' already exists")

        self.nodes[node_id] = agent
        self.edges.setdefault(node_id, set())
        self.reverse_edges.setdefault(node_id, set())
        self._is_compiled = False

    def add_edge(self, node1_id: str, node2_id: str) -> None:
        self._validate_edge_endpoint(node1_id, is_source=True)
        self._validate_edge_endpoint(node2_id, is_source=False)

        self.edges.setdefault(node1_id, set()).add(node2_id)
        self.reverse_edges.setdefault(node2_id, set()).add(node1_id)
        self._is_compiled = False

    def compile(self) -> None:
        if not self.nodes:
            raise ValueError("Graph has no nodes. Add nodes before compiling")

        if not self.edges.get(START):
            raise ValueError("Graph must have at least one edge from START")

        if not self.reverse_edges.get(END):
            raise ValueError("Graph must have at least one edge to END")

        reachable = self._reachable_from_start()
        can_reach_end = self._reverse_reachable_from_end()

        disconnected = [
            node_id
            for node_id in self.nodes
            if node_id not in reachable or node_id not in can_reach_end
        ]
        if disconnected:
            raise ValueError(
                "Every node must be on a valid START -> ... -> END path. "
                f"Disconnected nodes: {disconnected}"
            )

        self._compiled_order = self._topological_order()
        self._is_compiled = True

    def invoke(self, messages: Any) -> Any:
        if not self._is_compiled:
            raise RuntimeError("Graph is not compiled. Call compile() first")

        state = messages
        for node_id in self._compiled_order:
            state = self._invoke_node(node_id, state)

        return state

    def get_node_tools(self, node_id: str) -> list[ToolRegistration]:
        if node_id not in self.nodes:
            raise ValueError(f"Node '{node_id}' does not exist")
        return get_registered_tools(node=node_id)

    def _validate_edge_endpoint(self, node_id: str, *, is_source: bool) -> None:
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("Edge endpoint must be a non-empty string")

        if node_id == END and is_source:
            raise ValueError("END cannot be used as an edge source")
        if node_id == START and not is_source:
            raise ValueError("START cannot be used as an edge destination")

        if node_id not in (START, END) and node_id not in self.nodes:
            raise ValueError(f"Node '{node_id}' does not exist")

        self.edges.setdefault(node_id, set())
        self.reverse_edges.setdefault(node_id, set())

    def _reachable_from_start(self) -> set[str]:
        visited: set[str] = set()
        queue: deque[str] = deque([START])

        while queue:
            current = queue.popleft()
            for nxt in self.edges.get(current, set()):
                if nxt in (END, START) or nxt in visited:
                    continue
                visited.add(nxt)
                queue.append(nxt)

        return visited

    def _reverse_reachable_from_end(self) -> set[str]:
        visited: set[str] = set()
        queue: deque[str] = deque([END])

        while queue:
            current = queue.popleft()
            for prev in self.reverse_edges.get(current, set()):
                if prev in (START, END) or prev in visited:
                    continue
                visited.add(prev)
                queue.append(prev)

        return visited

    def _topological_order(self) -> list[str]:
        in_degree = {node_id: 0 for node_id in self.nodes}
        for source, targets in self.edges.items():
            if source in (START, END):
                continue
            for target in targets:
                if target in self.nodes:
                    in_degree[target] += 1

        queue: deque[str] = deque(node for node, degree in in_degree.items() if degree == 0)
        ordered: list[str] = []

        while queue:
            node = queue.popleft()
            ordered.append(node)
            for nxt in self.edges.get(node, set()):
                if nxt not in in_degree:
                    continue
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(ordered) != len(self.nodes):
            raise ValueError("Graph contains a cycle. Cycles are not supported")

        return ordered

    def _invoke_node(self, node_id: str, state: Any) -> Any:
        agent = self.nodes[node_id]

        if hasattr(agent, "invoke") and callable(getattr(agent, "invoke")):
            return agent.invoke(state)

        if hasattr(agent, "chat_text") and callable(getattr(agent, "chat_text")):
            if hasattr(agent, "set_messages") and callable(getattr(agent, "set_messages")):
                agent.set_messages(state)
                return agent.chat_text()
            return agent.chat_text(state)

        if isinstance(agent, Callable):
            return agent(state)

        raise TypeError(
            f"Node '{node_id}' agent is not invokable. "
            "Expected a callable, an object with invoke(state), or chat_text(...)"
        )