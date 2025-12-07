# From 32B to 8B: Domain-Specific Compression via Two-Stage Preference Learning

This repository contains code, data, and analysis for our research on teaching LLMs when to use tools and when NOT to use them, achieving **4x model compression** without quality loss.

## Key Results

| Model | Platform | No-Tool Accuracy | Tool Accuracy | Total |
|-------|----------|------------------|---------------|-------|
| Qwen3-32B | Fireworks | - | - | baseline |
| **Qwen3-8B DPO v2.2** | **Tinker** | **73%** | **100%** | **82%** |
| Qwen3-8B SFT baseline | Tinker | 18% | 100% | 47% |

**Main Finding:** Through two-stage training (SFT + DPO) with diverse rejected examples, we achieve:
- **4x smaller model** (8B vs 32B)
- **Same quality** (715 vs 722 avg tokens)
- **Intelligent tool calling** (knows when NOT to call tools)

## Repository Structure

```
tool-calling-paper/
├── README.md                          # This file
├── paper/
│   ├── main.tex                       # LaTeX paper source
│   ├── references.bib                 # Bibliography
│   └── figures/                       # Paper figures
├── notebooks/
│   ├── 01_data_exploration.ipynb      # Explore DPO datasets
│   ├── 02_training_analysis.ipynb     # Training metrics visualization
│   └── 03_results_comparison.ipynb    # DPO version comparison
├── data/
│   ├── dpo/                           # DPO training pairs (sample)
│   ├── metrics/                       # Training metrics
│   └── results/                       # Test results
├── configs/
│   ├── sft_config.py                  # SFT training configuration
│   └── dpo_config.py                  # DPO training configuration
└── CITATION.cff                       # Citation file
```

## Quick Start

### 1. Explore the Data
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

### 2. View Training Curves
```bash
jupyter notebook notebooks/02_training_analysis.ipynb
```

### 3. Compare Model Versions
```bash
jupyter notebook notebooks/03_results_comparison.ipynb
```

## Key Findings

### 1. Rejected Diversity Matters

We empirically validate the theoretical findings of [Cho et al. (2025)](https://arxiv.org/abs/2506.12725):

| Dataset | Examples | Rejected Type | No-Tool Accuracy |
|---------|----------|---------------|------------------|
| DPO v2 | 1,133 | **Uniform** | 27% |
| DPO v2.2 | 376 | **Diverse** | **73%** |

**376 diverse examples outperform 1,133 uniform examples!**

### 2. Two-Stage Training

```
Stage 1: SFT → Tool calling capability
Stage 2: DPO → Decision-making (when to use tools)
```

Critical: Start DPO from SFT checkpoint, NOT from another DPO checkpoint.

### 3. Optimal DPO Parameters

```python
config = {
    "dpo_beta": 0.1,        # Not 0.5
    "num_epochs": 2,        # Not 4+
    "learning_rate": 1e-6,
    "lr_schedule": "linear",
}
```

## Platform

This research was conducted using [Tinker](https://thinkingmachines.ai) from Thinking Machines Lab.

**Tinker Advantages:**
- Low-level training primitives
- Instant checkpointing
- LoRA cost sharing

## Citation

If you use this work, please cite:

```bibtex
@article{sergeyev2025compression,
  title={From 32B to 8B: Domain-Specific Compression via Two-Stage Preference Learning},
  author={Sergeyev, Dmitriy},
  year={2025},
  note={Research conducted using Tinker platform}
}
```

## Related Work

- [Cho et al. (2025) - Rejected Diversity in DPO](https://arxiv.org/abs/2506.12725)
- [Rafailov et al. (2023) - DPO Paper](https://arxiv.org/abs/2305.18290)
- [Tinker Cookbook](https://github.com/thinking-machines/tinker-cookbook)

## License

MIT License

---

*Last updated: 2025-12-07*
