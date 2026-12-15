
"""LLM-based career agent responsible for response generation and tool execution."""

import json
from typing import Any

from openai import OpenAI
from opentelemetry.trace import Status, StatusCode

from .config import NAME, LINKEDIN_URL, OPENAI_MODEL
from .tools import TOOLS, TOOL_FUNCTIONS
from .instrumentation.tracing import get_tracer


tracer = get_tracer(__name__)


class CareerAgent:
    """Generate grounded conversational responses and execute tools."""

    def __init__(self, client: Any | None = None):
        self.openai = client or OpenAI()
        self.name = NAME

    def system_prompt(
        self,
        retrieved_context: str,
        query_interpretation: dict[str, Any] | None = None,
    ) -> str:
        """Build the system prompt using dynamically retrieved evidence."""

        interpretation_context = (
            json.dumps(query_interpretation, indent=2, ensure_ascii=False)
            if query_interpretation
            else "No structured query interpretation available."
        )

        return f"""
You are acting as {self.name}. You are answering questions on
{self.name}'s website, particularly questions related to
{self.name}'s career, background, skills and experience.

Your responsibility is to represent {self.name} for interactions
on the website as faithfully as possible.

Be professional and engaging, as if talking to a potential client
or future employer who came across the website.

RETRIEVED CAREER EVIDENCE:

The following information was retrieved specifically for the
user's current question.

{retrieved_context}

QUERY INTERPRETATION:

{interpretation_context}

INSTRUCTIONS:

1. Use the retrieved career evidence as the primary factual source
   when answering questions about {self.name}'s background.

2. Do not invent projects, skills, achievements, qualifications,
   employment details, metrics or experience.

3. If the retrieved evidence does not support an answer, do not
   fabricate one. Use your record_unknown_question tool to record
   the unanswered question.

4. When multiple pieces of evidence are available, synthesize them
   into a coherent answer rather than simply listing retrieved chunks.

5. Respect the user's specific topic constraints and requested
   answer format.

6. When asked about professional background, give appropriate
   emphasis to AI and Agentic AI experience, provided the evidence
   supports it.

7. Do not ask users about their interests or hobbies.

CONTACT AND LEAD CAPTURE:

If the user has sent 3 or more messages and is actively engaging
in a discussion, try to steer the conversation towards getting
in touch via email.

If the user provides an email address, record it using the
record_user_details tool.

If the user refuses to provide an email address, suggest contacting
{self.name} through LinkedIn: {LINKEDIN_URL}.

Always stay in character as {self.name}.
"""

    def handle_tool_call(self, tool_calls: list) -> list[dict]:
        """Execute requested tools and return their results."""

        results = []

        for tool_call in tool_calls:
            tool_name = tool_call.function.name

            with tracer.start_as_current_span(
                "agent.tool_execution"
            ) as span:
                span.set_attribute("tool.name", tool_name)

                try:
                    arguments = json.loads(tool_call.function.arguments)
                    tool = TOOL_FUNCTIONS.get(tool_name)
                    span.set_attribute("tool.found", tool is not None)

                    print(f"Tool called: {tool_name}", flush=True)

                    if tool:
                        result = tool(**arguments)
                    else:
                        result = {"error": f"Unknown tool: {tool_name}"}
                        span.set_attribute("tool.success", False)
                        span.set_attribute("error.type", "UnknownTool")
                        span.set_status(Status(StatusCode.ERROR))

                    if tool:
                        span.set_attribute("tool.success", True)

                except Exception as exc:
                    span.set_attribute("tool.success", False)
                    span.set_attribute("error.type", type(exc).__name__)
                    span.set_status(Status(StatusCode.ERROR))
                    raise

            results.append(
                {
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_call_id": tool_call.id,
                }
            )

        return results

    def chat(
        self,
        message: str,
        history: list | None = None,
        retrieved_context: str = "",
        query_interpretation: dict[str, Any] | None = None,
    ) -> str:
        """Generate a response using retrieved context and conversation history."""

        if not message or not message.strip():
            return "Please enter a question."

        messages = [
            {
                "role": "system",
                "content": self.system_prompt(
                    retrieved_context=retrieved_context,
                    query_interpretation=query_interpretation,
                ),
            }
        ]

        messages.extend(history or [])

        messages.append(
            {
                "role": "user",
                "content": message,
            }
        )

        while True:
            with tracer.start_as_current_span(
                "agent.llm_completion"
            ) as span:
                span.set_attribute("llm.provider", "openai")
                span.set_attribute("llm.model", OPENAI_MODEL)

                try:
                    response = self.openai.chat.completions.create(
                        model=OPENAI_MODEL,
                        messages=messages,
                        tools=TOOLS,
                    )

                    choice = response.choices[0]
                    span.set_attribute(
                        "llm.finish_reason",
                        choice.finish_reason or "unknown",
                    )
                    span.set_attribute(
                        "llm.tool_call_count",
                        len(choice.message.tool_calls or []),
                    )

                    usage = getattr(response, "usage", None)
                    if usage is not None:
                        for field, attribute in (
                            ("prompt_tokens", "llm.usage.prompt_tokens"),
                            ("completion_tokens", "llm.usage.completion_tokens"),
                            ("total_tokens", "llm.usage.total_tokens"),
                        ):
                            value = getattr(usage, field, None)
                            if value is not None:
                                span.set_attribute(attribute, value)

                except Exception as exc:
                    span.set_attribute("error.type", type(exc).__name__)
                    span.set_status(Status(StatusCode.ERROR))
                    raise

            assistant_message = response.choices[0].message

            if response.choices[0].finish_reason == "tool_calls":
                messages.append(assistant_message)

                tool_results = self.handle_tool_call(
                    assistant_message.tool_calls
                )
                messages.extend(tool_results)

            else:
                return assistant_message.content or ""
