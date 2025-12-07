"""
SFT (Supervised Fine-Tuning) Configuration for V3 Dataset

This configuration was used to train the base model with tool calling capability.
Platform: Tinker (Thinking Machines Lab)
"""

from dataclasses import dataclass


@dataclass
class SFTConfig:
    """Configuration for SFT training."""

    # Dataset
    dataset: str = "training_dataset_v3_tinker.jsonl"

    # Model
    model_name: str = "Qwen/Qwen3-8B"

    # Training
    num_epochs: int = 5
    learning_rate: float = 1e-5
    lr_schedule: str = "linear"
    batch_size: int = 64
    max_length: int = 16384

    # LoRA
    lora_rank: int = 32

    # Infrastructure
    num_replicas: int = 8
    save_every: int = 100
    eval_every: int = 50


# Example usage:
# config = SFTConfig()
# result = train_sl.train(config)
