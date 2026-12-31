"""Shared backend helper for running examples either against live aieco-brain or offline demo mode."""

from __future__ import annotations

import json
from typing import Any, Iterator

from aiecosystem import (
    Brain,
    ChatResult,
    EmbeddingResult,
    FeaturesResult,
    ImageResult,
    SegmentResult,
    UpscaleResult,
)

# 1x1 transparent PNG bytes for offline multimodal demos
_SAMPLE_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _DemoModels:
    def get(self, model_id: str) -> None:
        return None

    def list(self, include_disabled: bool = False) -> list[Any]:
        return []

    def by_capability(self, cap: str) -> list[Any]:
        return []


class DemoBrain:
    """Offline Brain stand-in used when aieco-brain is not running."""

    def __init__(self) -> None:
        self.models = _DemoModels()

    def model(self, model_id: str, **default_params: Any) -> Any:
        from aiecosystem import ChatModel

        return ChatModel(self, model_id, **default_params)

    def chat(self, prompt_or_messages: Any, *, model: str | None = None, **kwargs: Any) -> ChatResult:
        if isinstance(prompt_or_messages, str):
            user_text = prompt_or_messages
        else:
            user_text = next(
                (str(m.get("content") or "") for m in reversed(prompt_or_messages) if m.get("role") == "user"),
                "",
            )

        if isinstance(prompt_or_messages, list) and any(m.get("role") == "tool" for m in prompt_or_messages):
            tool_outputs = [m["content"] for m in prompt_or_messages if m.get("role") == "tool"]
            return ChatResult(model=model or "demo", text=f"Completed with tools: {' | '.join(tool_outputs)}")

        if kwargs.get("tools") and "TOOL:" in user_text:
            _, _, rest = user_text.partition("TOOL:")
            tname, _, arg_json = rest.strip().splitlines()[0].partition(" ")
            return ChatResult(
                model=model or "demo",
                text="",
                tool_calls=[
                    {
                        "id": "call_demo_1",
                        "type": "function",
                        "function": {"name": tname.strip(), "arguments": arg_json.strip() or "{}"},
                    }
                ],
            )

        if kwargs.get("response_format", {}).get("type") == "json_object":
            if "Extract key entities" in user_text:
                return ChatResult(
                    model=model or "demo",
                    text=json.dumps(
                        {
                            "entities": [
                                {"id": "OrderService", "kind": "service", "observations": ["Handles checkout"]},
                                {"id": "PostgresPool", "kind": "database", "observations": ["Primary SQL store"]},
                            ],
                            "relations": [
                                {"source": "OrderService", "predicate": "connects_to", "target": "PostgresPool"}
                            ],
                        }
                    ),
                )
            return ChatResult(
                model=model or "demo",
                text=json.dumps({"steps": ["Analyze goal", "Execute tools", "Verify output"]}),
            )

        return ChatResult(model=model or "demo", text=f"[DemoBrain:{model or 'primary'}] {user_text[:100]}")

    def stream(self, prompt_or_messages: Any, *, model: str | None = None, **kwargs: Any) -> Iterator[str]:
        for word in self.chat(prompt_or_messages, model=model, **kwargs).text.split(" "):
            yield word + " "

    def embed(self, inputs: str | list[str], *, task_type: str | None = None, model: str | None = None) -> EmbeddingResult:
        items = [inputs] if isinstance(inputs, str) else list(inputs)
        vecs = [
            [
                float(t.lower().count("unix") + t.lower().count("ipc") + 0.1),
                float(t.lower().count("rag") + t.lower().count("vector") + 0.1),
                float(t.lower().count("graph") + t.lower().count("artex") + 0.1),
                float(t.lower().count("lora") + t.lower().count("agent") + 0.1),
            ]
            for t in items
        ]
        return EmbeddingResult(model=model or "nomic_embed", dimensions=4, vectors=vecs)

    def generate_image(self, prompt: str, *, width: int = 512, height: int = 512, **kwargs: Any) -> ImageResult:
        return ImageResult(model=kwargs.get("model") or "qwen_image_edit", bytes_data=_SAMPLE_PNG, width=width, height=height)

    def upscale(self, image: Any, **kwargs: Any) -> UpscaleResult:
        return UpscaleResult(model="ultrasharp_upscale", input_size=(1, 1), output_size=(4, 4), bytes_data=_SAMPLE_PNG)

    def segment(self, image: Any, **kwargs: Any) -> SegmentResult:
        import base64

        return SegmentResult(
            {
                "model": "cpsam_segmentation",
                "instance_count": 1,
                "mask_png_base64": base64.b64encode(_SAMPLE_PNG).decode("ascii"),
                "mask_width": 1,
                "mask_height": 1,
            }
        )

    def features(self, image: Any, **kwargs: Any) -> FeaturesResult:
        return FeaturesResult({"features": [1.0, 0.5, 0.25], "patch_grid": [1, 1]})

    def ocr(self, image: Any, prompt: str | None = None, **kwargs: Any) -> ChatResult:
        return ChatResult(model="unlimited_ocr_2", text="Extracted OCR markdown text.")


def get_brain(live: bool = False) -> Any:
    if live:
        return Brain(auto_start=True)
    b = Brain()
    if b.is_running():
        return b
    return DemoBrain()
