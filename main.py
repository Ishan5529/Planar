from agent import define_agent
from messages import Messages


def main() -> None:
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
