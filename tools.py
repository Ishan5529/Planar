from __future__ import annotations

from typing import Any, Callable, TypeAlias, TypeVar, cast

from pydantic import BaseModel, ConfigDict

NodeId: TypeAlias = str
NodeInput: TypeAlias = NodeId | list[NodeId] | tuple[NodeId, ...] | set[NodeId]
ToolDescription: TypeAlias = dict[str, Any]

F = TypeVar("F", bound=Callable[..., Any])


class ToolRegistration(BaseModel):
    """
    Metadata captured for a function marked as an AI tool.

    This is graph-agnostic on purpose: consumers can decide how to use node IDs.
    """

    function: Callable[..., Any]
    nodes: tuple[NodeId, ...]
    description: ToolDescription

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)


_TOOL_REGISTRY: list[ToolRegistration] = []


def _normalize_nodes(node: NodeInput) -> tuple[NodeId, ...]:
    if isinstance(node, str):
        normalized = (node,)
    else:
        normalized = tuple(node)

    if not normalized:
        raise ValueError("AITool requires at least one node id")

    for node_id in normalized:
        if not isinstance(node_id, str) or not node_id.strip():
            raise TypeError("All node ids must be non-empty strings")

    return tuple(dict.fromkeys(normalized))


def AITool(node: NodeInput, tool_description: ToolDescription) -> Callable[[F], F]:
    """
    Mark a function as a tool available to one or more graph node IDs.

    Args:
        node: A single node id or a collection of node ids.
        tool_description: Tool metadata (for example: name, schema, or custom fields).

    Returns:
        A decorator that tags the function and stores registration metadata.
    """

    if not isinstance(tool_description, dict):
        raise TypeError("tool_description must be a dictionary")

    nodes = _normalize_nodes(node)

    def decorator(func: F) -> F:
        registration = ToolRegistration(
            function=func,
            nodes=nodes,
            description=tool_description,
        )

        _TOOL_REGISTRY.append(registration)

        # Attach lightweight metadata to the function for direct introspection.
        setattr(func, "__ai_tool__", True)
        setattr(func, "__ai_tool_nodes__", nodes)
        setattr(func, "__ai_tool_description__", tool_description)

        return func

    return decorator


def get_registered_tools(node: NodeId | None = None) -> list[ToolRegistration]:
    """
    Retrieve all tools, or only tools available for a specific node id.
    """

    if node is None:
        return list(_TOOL_REGISTRY)

    return [tool for tool in _TOOL_REGISTRY if node in tool.nodes]


def is_ai_tool(func: Callable[..., Any]) -> bool:
    """
    Check whether a callable has been marked with @AITool.
    """

    return bool(getattr(func, "__ai_tool__", False))


def get_tool_description(func: Callable[..., Any]) -> ToolDescription:
    """
    Get decorator metadata attached by @AITool.
    """

    metadata = getattr(func, "__ai_tool_description__", None)
    if not isinstance(metadata, dict):
        raise ValueError("Function is not decorated with @AITool")

    return cast(ToolDescription, metadata)
