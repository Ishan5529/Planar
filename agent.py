from __future__ import annotations

import json
from typing import Any, Literal
from urllib import error, request

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from messages import Messages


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

	@property
	def model(self) -> str:
		return self._config.model

	def set_messages(self, messages: Messages) -> None:
		if not isinstance(messages, Messages):
			raise TypeError("messages must be an instance of Messages")
		self.messages = messages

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


def define_agent(
	api_key: str,
	model: str,
	messages: Messages,
	base_url: str = "https://api.openai.com/v1",
	timeout_seconds: int = 60,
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
		**kwargs,
	)
