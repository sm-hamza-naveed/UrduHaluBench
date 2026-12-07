# Software environment

Versions were **not pinned at run time**. They were recorded on 8 December 2026 with `pip freeze` in the same two
environments that produced the results. The Colab runtime may have changed since the open-model run (12 November 2026).

## Google Colab (Tesla T4, 15 GB) — open-model generation (`notebooks/run_open_models.ipynb`) and HHEM
| Package | Version |
|---|---|
| torch | 2.14.1+cu130 |
| transformers | 5.24.1 |
| accelerate | 1.16.0 |
| huggingface_hub | 1.33.0 |
| tokenizers | 0.23.3 |
| safetensors | 0.8.0 |
| pandas | 2.2.3 |
| numpy | 2.4.6 |

`bitsandbytes` (needed for 4-bit NF4 loading) is installed by the notebook and does not appear in the freeze of a fresh runtime.

## Local machine (Windows) — Claude Haiku generation, LLM judge / RAGAS-style detectors, evaluation and statistics
| Package | Version |
|---|---|
| anthropic | 2.8.0 |
| openai | 3.49.0 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| statsmodels | 0.15.0 |
| matplotlib | 3.11.2 |
| transformers | 5.22.1 |
| python-dotenv | 1.2.4 |

## Models
| Role | Model | Identifier |
|---|---|---|
| Generator | Claude Haiku 5.5 | `claude-haiku-5-5` (Anthropic API) |
| Generator | Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` (4-bit NF4) |
| Generator | Qwen3-8B | `Qwen/Qwen3-8B` (4-bit NF4, thinking off) |
| Labelling assistant | Claude Opus 5.5 | `claude-opus-5-5` |
| Detector | HHEM-2.1-Open | `vectara/hallucination_evaluation_model` |
| Judge | GPT-6.2 Astra | `gpt-6.2-astra` (OpenAI API, 4 Dec 2026) |
| Judge | GPT-4o-mini | `gpt-4o-mini` (OpenAI API, 4 Dec 2026) |
