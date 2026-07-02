from agent import define_agent
from messages import Messages
from tools import AITool, get_tool_description, get_registered_tools

@AITool(
        node="space_fun_fact_node",
        tool_description={
            "name": "space_fun_fact",
            "description": "Provides a short fun fact about space.",
            "schema": {
                "input": None,
                "output": [
                    {
                        "type": "dictionary",
                        "properties": {
                            "fact": {"type": "string", "description": "A short fun fact about space."},
                        }
                    }
                ]
            },
        })
def space_fun_fact() -> dict:
    """
    Returns a short fun fact about space.
    """
    return {"fact": "Did you know that a day on Venus is longer than a year on Venus?"}

def main() -> None:
    # print(get_tool_description(space_fun_fact))  # This line is just to demonstrate retrieving the tool description.
    print(get_registered_tools())  # This line is just to demonstrate retrieving registered tools.
    messages = Messages()
    messages.SystemMessage("You are a concise and helpful assistant.")
    messages.UserMessage("Give me one short fun fact about space.")

    agent = define_agent(
        api_key="<api_key>",
        model="<model_name>",
        messages=messages,
        base_url="<base_url>"
    )

    try:
        response_text = agent.chat_text()
        print(response_text)
    except Exception as exc:
        print(f"Chat request failed: {exc}")


if __name__ == "__main__":
    main()
