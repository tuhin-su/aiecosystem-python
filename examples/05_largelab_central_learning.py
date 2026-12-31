"""Example 05: AIEcosystem Facade, LargeLab Central Learning, Skill Distillation & LoRA Training."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from _demo_backend import get_brain
from aiecosystem import AIEcosystem, EvalCase, LoraTrainingConfig


def main() -> None:
    brain = get_brain(live="--live" in sys.argv)

    with tempfile.TemporaryDirectory() as tmp:
        ai = AIEcosystem(brain=brain, workspace_dir=tmp)
        ai.learn("LargeLab curates high-reward agent trajectories into LoRA training datasets.")

        coder = ai.agent("coder")
        reviewer = ai.agent("reviewer")

        coder.run("Implement an O(1) LRU cache in Python.")
        reviewer.run("Review the LRU cache for thread safety.")

        # Distill a shared skill from recorded central experiences
        sk = ai.distill_skill("python_cache_patterns", min_reward=0.7)
        print("Distilled skill:", sk.name, "-", sk.description)

        # Evaluate agent
        report = ai.evaluate(coder, [EvalCase(prompt="Explain LRU eviction", expected_substring="DemoBrain")])
        print(f"Eval report: {report.passed}/{report.total} avg={report.avg_score}")

        # Train a new LoRA from curated central experiences
        def demo_trainer(cfg: LoraTrainingConfig, train_file: Path, eval_file: Path | None) -> Path:
            out = train_file.parent / f"{cfg.lora_name}.safetensors"
            out.write_bytes(b"demo-lora-weights")
            return out

        run = ai.train_lora("largelab_coder_v1", trainer_fn=demo_trainer, auto_import=False)
        print("Training run:", run.status, "samples:", run.sample_count, "artifact:", run.artifact_path)
        print("Hub stats:", ai.stats())


if __name__ == "__main__":
    main()
