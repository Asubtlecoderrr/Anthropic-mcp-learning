import os
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types


@dataclass
class GeminiResponse:
    text: str
    tool_calls: list[dict[str, Any]]
    model_tool_content: types.Content | None = None


class Gemini:
    def __init__(self, model: str):
        api_key = os.getenv("GEMINI_API_KEY", "")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def add_user_message(self, messages: list[dict[str, Any]], message: Any):
        if isinstance(message, list):
            for item in message:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item["tool_call_id"],
                        "name": item["name"],
                        "content": item["content"],
                        "is_error": item.get("is_error", False),
                    }
                )
            return

        messages.append({"role": "user", "content": str(message)})

    def add_assistant_message(
        self, messages: list[dict[str, Any]], response: GeminiResponse
    ):
        if response.text:
            messages.append({"role": "assistant", "content": response.text})

        if response.model_tool_content is not None:
            messages.append(
                {
                    "role": "model_content",
                    "content": response.model_tool_content,
                }
            )
        elif response.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "tool_calls": response.tool_calls,
                }
            )

    def text_from_message(self, response: GeminiResponse):
        return response.text

    def _build_contents_from_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[types.Content]:
        contents: list[types.Content] = []

        for message in messages:
            role = message.get("role")

            if role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part(text=str(message.get("content", "")))],
                    )
                )
            elif role == "assistant" and message.get("content"):
                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part(text=str(message.get("content", "")))],
                    )
                )
            elif role == "assistant" and message.get("tool_calls"):
                parts = []
                for tool_call in message["tool_calls"]:
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                id=tool_call["id"],
                                name=tool_call["name"],
                                args=tool_call.get("args", {}),
                            )
                        )
                    )
                contents.append(types.Content(role="model", parts=parts))
            elif role == "model_content" and message.get("content"):
                # Keep original model content untouched so function_call metadata
                # (for example thought signatures) survives the tool round trip.
                contents.append(message["content"])
            elif role == "tool":
                response_payload = {
                    "result": message.get("content", ""),
                    "is_error": message.get("is_error", False),
                }
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id=message["tool_call_id"],
                                    name=message["name"],
                                    response=response_payload,
                                )
                            )
                        ],
                    )
                )

        return contents

    def _build_tools(self, tools: list[dict[str, Any]]) -> list[types.Tool]:
        if not tools:
            return []

        declarations = []
        for tool in tools:
            declarations.append(
                types.FunctionDeclaration(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=tool.get("input_schema", {"type": "object"}),
                )
            )

        return [types.Tool(function_declarations=declarations)]

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ) -> GeminiResponse:
        del stop_sequences, thinking, thinking_budget

        config = types.GenerateContentConfig(
            temperature=temperature,
            tools=self._build_tools(tools or []),
            system_instruction=system,
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=self._build_contents_from_messages(messages),
            config=config,
        )

        text = response.text or ""
        tool_calls: list[dict[str, Any]] = []

        candidates = getattr(response, "candidates", []) or []
        model_tool_content: types.Content | None = None
        if candidates:
            first_content = getattr(candidates[0], "content", None)
            parts = getattr(first_content, "parts", []) or []
            for i, part in enumerate(parts):
                function_call = getattr(part, "function_call", None)
                if function_call:
                    args = getattr(function_call, "args", {}) or {}
                    tool_calls.append(
                        {
                            "id": getattr(function_call, "id", f"tool_call_{i}"),
                            "name": function_call.name,
                            "args": args,
                        }
                    )
            if tool_calls:
                model_tool_content = first_content

        return GeminiResponse(
            text=text,
            tool_calls=tool_calls,
            model_tool_content=model_tool_content,
        )