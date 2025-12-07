"""
DPO (Direct Preference Optimization) Configuration for DPO v2.2

This configuration was used to train the model to distinguish
when to use tools vs when NOT to use tools.

Key findings:
- beta=0.1 works better than beta=0.5 (more aggressive preference learning)
- 2 epochs is optimal (4+ epochs causes overfitting)
- Start from SFT checkpoint, NOT from another DPO checkpoint
- Rejected diversity is critical (diverse > uniform)

Platform: Tinker (Thinking Machines Lab)
"""

from dataclasses import dataclass


@dataclass
class DPOConfig:
    """Configuration for DPO training."""

    # Dataset
    dataset: str = "no_tool_dpo_diverse.jsonl"  # 376 diverse pairs

    # Model
    model_name: str = "Qwen/Qwen3-8B"

    # CRITICAL: Start from SFT checkpoint, not DPO!
    # Use your own SFT checkpoint path here
    load_checkpoint_path: str = "<YOUR_SFT_CHECKPOINT>" # for example tinker://

    # DPO Hyperparameters
    dpo_beta: float = 0.1  # NOT 0.5!
    num_epochs: int = 2    # NOT 4!
    learning_rate: float = 1e-6
    lr_schedule: str = "linear"

    # LoRA
    lora_rank: int = 32

    # Infrastructure
    num_replicas: int = 8
    save_every: int = 20
    eval_every: int = 10


# Key learnings from experiments:
#
# DPO v2 (FAILURE): 1133 examples with UNIFORM rejected
#   - All rejected examples had same tool call pattern
#   - Model only learned to reject that specific pattern
#   - Result: 27% no-tool accuracy (WORSE than DPO v1!)
#
# DPO v2.2 (SUCCESS): 376 examples with DIVERSE rejected
#   - Rejected examples varied: search_resources, get_talent_dynamics, get_talent_tips
#   - Model learned to reject ANY unnecessary tool call
#   - Result: 73% no-tool accuracy (+37pp improvement!)
#
# Conclusion: Quality > Quantity for DPO training
