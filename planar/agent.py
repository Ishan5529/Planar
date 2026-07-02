from __future__ import annotations

import json
from inspect import signature
from typing import Any, Callable, Literal
from urllib import error, request

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from .messages import Messages
from .tools import ToolRegistration


class OpenAIMessage(BaseModel):
	role: Literal["system", "user", "assistant", "tool"]
	content: Any

	model_config = ConfigDict(extra="allow")


class AgentConfig(BaseModel):
	api_key: SecretStr
	model: str = Field(min_length=1)
	base_url: str = "https://api.openai.com/v1"
	timeout_seconds: int = Field(default=60, gt=0)


class ChatCompletionRequest(BaseModel):
	model: str
	messages: list[OpenAIMessage]
	temperature: float | None = None
	max_tokens: int | None = None

	model_config = ConfigDict(extra="allow")


class ResponseMessage(BaseModel):
	content: Any = ""

	model_config = ConfigDict(extra="allow")


class ResponseChoice(BaseModel):
	message: ResponseMessage

	model_config = ConfigDict(extra="allow")


class ChatCompletionResponse(BaseModel):
	choices: list[ResponseChoice] = Field(default_factory=list)

	model_config = ConfigDict(extra="allow")


class OpenAIAgentAdapter:
	"""
	Adapter for OpenAI Chat Completions using a Messages object.
	"""

	def __init__(
		self,
		api_key: str,
		model: str,
		messages: Messages,
		base_url: str = "https://api.openai.com/v1",
		timeout_seconds: int = 60,
		tools: list[ToolRegistration] | None = None,
	) -> None:
		if not isinstance(messages, Messages):
			raise TypeError("messages must be an instance of Messages")

		self._config = AgentConfig(
			api_key=api_key,
			model=model,
			base_url=base_url,
			timeout_seconds=timeout_seconds,
		)
		self.messages = messages
		self.tools = list(tools or [])

	@property
	def model(self) -> str:
		return self._config.model

	def set_messages(self, messages: Messages) -> None:
		if not isinstance(messages, Messages):
			raise TypeError("messages must be an instance of Messages")
		self.messages = messages

	def set_tools(self, tools: list[ToolRegistration] | None) -> None:
		self.tools = list(tools or [])

	def _validated_openai_messages(self, messages: Messages) -> list[OpenAIMessage]:
		raw_messages = messages.get_messages()
		return [OpenAIMessage.model_validate(msg) for msg in raw_messages]

	def _post_json(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
		url = f"{self._config.base_url.rstrip('/')}/{endpoint.lstrip('/')}"
		body = json.dumps(payload).encode("utf-8")
		req = request.Request(
			url=url,
			data=body,
			headers={
				"Authorization": f"Bearer {self._config.api_key.get_secret_value()}",
				"Content-Type": "application/json",
			},
			method="POST",
		)

		try:
			with request.urlopen(req, timeout=self._config.timeout_seconds) as response:
				response_data = response.read().decode("utf-8")
				return json.loads(response_data)
		except error.HTTPError as exc:
			details = exc.read().decode("utf-8", errors="replace")
			raise RuntimeError(
				f"OpenAI API HTTP error {exc.code}: {details}"
			) from exc
		except error.URLError as exc:
			raise RuntimeError(f"OpenAI API connection error: {exc.reason}") from exc

	def chat(
		self,
		messages: Messages | None = None,
		*,
		temperature: float | None = None,
		max_tokens: int | None = None,
		extra_params: dict[str, Any] | None = None,
	) -> ChatCompletionResponse:
		active_messages = self._validated_openai_messages(messages or self.messages)

		request_payload = ChatCompletionRequest(
			model=self.model,
			messages=active_messages,
			temperature=temperature,
			max_tokens=max_tokens,
		)
		payload = request_payload.model_dump(exclude_none=True)
		if extra_params:
			payload.update(extra_params)

		raw_response = self._post_json("chat/completions", payload)
		return ChatCompletionResponse.model_validate(raw_response)

	def chat_text(
		self,
		messages: Messages | None = None,
		*,
		temperature: float | None = None,
		max_tokens: int | None = None,
		extra_params: dict[str, Any] | None = None,
	) -> str:
		response = self.chat(
			messages,
			temperature=temperature,
			max_tokens=max_tokens,
			extra_params=extra_params,
		)

		if not response.choices:
			raise RuntimeError("OpenAI API returned no choices")

		content = response.choices[0].message.content

		if isinstance(content, str):
			return content

		if isinstance(content, list):
			text_chunks: list[str] = []
			for part in content:
				if isinstance(part, dict) and part.get("type") == "text":
					text_chunks.append(str(part.get("text", "")))
			return "".join(text_chunks)

		return str(content)

	def chat_text_with_tools(
		self,
		*,
		messages: Messages,
		tools: list[dict[str, Any]],
		tool_executor: Callable[[str, dict[str, Any]], Any],
		max_tool_round_trips: int = 16,
		temperature: float | None = None,
		max_tokens: int | None = None,
		extra_params: dict[str, Any] | None = None,
	) -> str:
		if max_tool_round_trips <= 0:
			raise ValueError("max_tool_round_trips must be greater than 0")

		conversation = [
			message.model_dump(exclude_none=True)
			for message in self._validated_openai_messages(messages)
		]

		for _ in range(max_tool_round_trips):
			payload: dict[str, Any] = {
				"model": self.model,
				"messages": conversation,
				"tools": tools,
				"tool_choice": "auto",
			}
			if temperature is not None:
				payload["temperature"] = temperature
			if max_tokens is not None:
				payload["max_tokens"] = max_tokens
			if extra_params:
				payload.update(extra_params)

			raw_response = self._post_json("chat/completions", payload)
			choices = raw_response.get("choices", [])
			if not choices:
				raise RuntimeError("OpenAI API returned no choices")

			message = choices[0].get("message", {})
			if not isinstance(message, dict):
				raise RuntimeError("OpenAI API returned an invalid message payload")

			conversation.append(message)

			tool_calls = message.get("tool_calls", [])
			if not isinstance(tool_calls, list) or not tool_calls:
				return self._coerce_content_to_text(message.get("content", ""))

			for tool_call in tool_calls:
				if not isinstance(tool_call, dict):
					continue

				tool_call_id = str(tool_call.get("id", "")).strip()
				function_payload = tool_call.get("function", {})
				if not isinstance(function_payload, dict):
					continue

				tool_name = str(function_payload.get("name", "")).strip()
				arguments_raw = function_payload.get("arguments", "{}")

				if not tool_call_id or not tool_name:
					continue

				arguments = self._parse_tool_arguments(arguments_raw)
				tool_result = tool_executor(tool_name, arguments)

				conversation.append(
					{
						"role": "tool",
						"tool_call_id": tool_call_id,
						"name": tool_name,
						"content": str(tool_result),
					}
				)

		raise RuntimeError("Model did not produce a final answer before tool round-trip limit")

	@staticmethod
	def _parse_tool_arguments(arguments_raw: Any) -> dict[str, Any]:
		if isinstance(arguments_raw, dict):
			return arguments_raw

		if not isinstance(arguments_raw, str) or not arguments_raw.strip():
			return {}

		try:
			parsed = json.loads(arguments_raw)
		except json.JSONDecodeError:
			return {}

		if isinstance(parsed, dict):
			return parsed

		return {}

	@staticmethod
	def _coerce_content_to_text(content: Any) -> str:
		if isinstance(content, str):
			return content

		if isinstance(content, list):
			text_chunks: list[str] = []
			for part in content:
				if isinstance(part, dict) and part.get("type") == "text":
					text_chunks.append(str(part.get("text", "")))
			return "".join(text_chunks)

		return str(content)

	def invoke(
		self,
		messages: Messages | None = None,
		*,
		temperature: float | None = None,
		max_tokens: int | None = None,
		extra_params: dict[str, Any] | None = None,
		max_tool_round_trips: int = 16,
	) -> str:
		active_messages = messages or self.messages

		if self.tools:
			tool_specs = self._build_openai_tools_from_registered(self.tools)
			if tool_specs:
				return self.chat_text_with_tools(
					messages=active_messages,
					tools=tool_specs,
					tool_executor=self._execute_registered_tool,
					max_tool_round_trips=max_tool_round_trips,
					temperature=temperature,
					max_tokens=max_tokens,
					extra_params=extra_params,
				)

		return self.chat_text(
			messages=active_messages,
			temperature=temperature,
			max_tokens=max_tokens,
			extra_params=extra_params,
		)

	@staticmethod
	def _build_openai_tools_from_registered(registrations: list[ToolRegistration]) -> list[dict[str, Any]]:
		tool_specs: list[dict[str, Any]] = []

		for tool in registrations:
			name = str(tool.description.get("name", "")).strip()
			if not name:
				continue

			description = str(tool.description.get("description", "")).strip()
			parameters = tool.description.get("parameters")
			if not isinstance(parameters, dict):
				parameters = {
					"type": "object",
					"properties": {},
					"additionalProperties": False,
				}

			tool_specs.append(
				{
					"type": "function",
					"function": {
						"name": name,
						"description": description,
						"parameters": parameters,
					},
				}
			)

		return tool_specs

	def _execute_registered_tool(self, tool_name: str, args: dict[str, Any]) -> str:
		for tool in self.tools:
			description_name = str(tool.description.get("name", "")).strip()
			if description_name != tool_name:
				continue

			func_sig = signature(tool.function)
			if not func_sig.parameters:
				result = tool.function()
			else:
				result = tool.function(**args)

			if isinstance(result, str):
				return result
			return str(result)

		raise ValueError(f"Tool '{tool_name}' is not registered on this agent")


def define_agent(
	api_key: str,
	model: str,
	messages: Messages,
	base_url: str = "https://api.openai.com/v1",
	timeout_seconds: int = 60,
	tools: list[ToolRegistration] | None = None,
	**kwargs: Any,
) -> OpenAIAgentAdapter:
	"""
	Convenience factory to define the agent from Messages input.
	"""
	return OpenAIAgentAdapter(
		api_key=api_key,
		model=model,
		messages=messages,
		base_url=base_url,
		timeout_seconds=timeout_seconds,
		tools=tools,
		**kwargs,
	)
