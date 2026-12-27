import json
from typing import Any, AsyncGenerator, Optional

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types
from pydantic import ConfigDict

from .imagen_tool import ImagenTool


class CustomImageAgent(BaseAgent):
    """Custom imperative ADK BaseAgent that calls Nano Banana 3 directly via ImagenTool."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    imagen_tool: Optional[Any] = None

    def __init__(self, name: str = "custom_image_agent", description: str = ""):
        super().__init__(
            name=name,
            description=description
            or "Directly generates children's book illustrations using Gemini Nano Banana 3.",
        )
        self.imagen_tool = ImagenTool()

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        user_text = ""
        if ctx.user_content and ctx.user_content.parts:
            user_text = " ".join(
                p.text for p in ctx.user_content.parts if getattr(p, "text", None)
            ).strip()

        style_prefix = (
            "Children's book cartoon illustration with bright vibrant colors, "
            "bold outlines, simple shapes, friendly characters, no text. "
        )

        # Soporta tanto JSON estructurado (desde StoryGen) como texto libre (desde adk web)
        try:
            data = json.loads(user_text)
            scene_desc = data.get("scene_description", user_text)
            char_descs = data.get("character_descriptions", {})
            char_text = ""
            if isinstance(char_descs, dict) and char_descs:
                char_text = " Characters: " + "; ".join(
                    f"{k}: {v}" for k, v in char_descs.items()
                )
            image_prompt = f"{style_prefix}{scene_desc}{char_text}"
        except (json.JSONDecodeError, TypeError):
            image_prompt = f"{style_prefix}{user_text}"

        result_json = await self.imagen_tool.run(prompt=image_prompt, aspect_ratio="1:1")

        # Guardar en el estado de sesión para que main.py pueda leerlo
        ctx.session.state["image_result"] = result_json

        yield Event(
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part(text=result_json)],
            ),
        )


print("Initializing custom_image_agent with gemini-nano-banana-3...")

root_agent = CustomImageAgent(name="custom_image_agent")
custom_image_agent = root_agent
