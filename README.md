# Planar

Planar is a lightweight, LangGraph-style orchestration framework for building multi-node LLM workflows with conditional edges and tool routing.

## Features

- Directed graph execution with explicit `START` and `END` nodes.
- Conditional edge routing.
- Tool registration via `@AITool` and node-level tool filtering.
- OpenAI-compatible agent adapter with optional tool-calling loop.

## Python Version

This project supports Python 3.10 and above.

## Installation

### 1. Install from local path

```bash
uv add /path/to/planar
```

### 2. Install from Git (recommended for multi-repo reuse)

```bash
uv add "planar @ git+ssh://git@github.com/<your-user>/<your-repo>.git@v0.1.0"
```

### 3. Build artifacts locally

```bash
uv build
```

This creates wheel and source distribution files in `dist/`.

## Publishing Options

- Private index (recommended for internal use): GitHub Packages, Azure Artifacts, or another internal registry.
- Public index: PyPI, when your API is stable and ready for public maintenance.

## Project Structure

```text
planar/
	__init__.py
	agent.py
	graph.py
	messages.py
	tools.py
main.py
pyproject.toml
```

## Quick Example

```python
from planar import Graph, START, END

graph = Graph()

def step_one(state: dict) -> dict:
		state["a"] = 1
		return state

def step_two(state: dict) -> dict:
		state["b"] = state["a"] + 1
		return state

graph.add_node("one", step_one)
graph.add_node("two", step_two)
graph.add_edge(START, "one")
graph.add_edge("one", "two")
graph.add_edge("two", END)
graph.compile()

print(graph.invoke({}))
```

## Running the Demo Script

```bash
uv run main.py
```
