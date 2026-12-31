"""Example 01: Core Brain, Typed Model Handles, RAM-Only Multimodal Pipeline & ModelSet."""

from __future__ import annotations

import sys

from _demo_backend import get_brain
from aiecosystem import (
    ChatModel,
    EmbeddingModel,
    ImageGenModel,
    LoRAs,
    ModelSet,
    OcrModel,
    OnnxModel,
    Schedulers,
    UpscaleModel,
)


def main() -> None:
    brain = get_brain(live="--live" in sys.argv)

    # 1. ChatModel
    chat = ChatModel(brain)
    print("Chat:", chat.ask("Explain AF_UNIX IPC in one sentence.").text)

    # 2. EmbeddingModel + cosine similarity
    emb = EmbeddingModel(brain)
    vecs = emb.embed_documents(["Unix domain sockets", "Graph workflows", "LoRA training"])
    print("Cosine matrix:", [[round(v, 3) for v in row] for row in vecs.cosine_matrix()])

    # 3. RAM-only ImageGen -> Segment -> Inpaint -> Upscale -> DINOv2 Features
    gen = ImageGenModel(brain).with_params(
        steps=8,
        scheduler=Schedulers.KARRAS,
        loras=[LoRAs.LIGHTNING_8STEPS, (LoRAs.QWEN_EDIT_SKIN, 0.7)],
    )
    img = gen.generate("A serene mountain lake at dawn", width=512, height=512)

    onnx = OnnxModel(brain)
    seg = onnx.segment(img)
    inpainted = gen.inpaint(img, seg.mask_image(), "Golden sunrise reflections")
    upscaled = UpscaleModel(brain).upscale(inpainted)
    print("Upscaled bytes in RAM:", len(upscaled.to_bytes()))

    f1 = onnx.features(img)
    f2 = onnx.features(inpainted)
    print("Visual feature cosine:", round(f1.cosine(f2), 4))

    # 4. OCR directly from RAM ImageResult
    print("OCR:", OcrModel(brain).read(upscaled).text)

    # 5. ModelSet parallel fan-out
    mset = ModelSet(brain, ["primary", "secondary"])
    answers = mset.ask_all("Give one tip for fast Python.", parallel=True, max_workers=2)
    print("ModelSet parallel keys:", list(answers.keys()))


if __name__ == "__main__":
    main()
