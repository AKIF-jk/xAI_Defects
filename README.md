---
title: AdaptCLIP Defect Inspector
sdk: gradio
app_file: demo_app.py
pinned: false
---

<div align="center">

# AdaptCLIP Explainable Defect Inspector

**Industrial defect detection that shows where the defect is, why the model flagged it, and says so in one plain sentence. Zero-shot, no labelled defects needed.**

[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Space-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/AkifJK/xAI_Defect)
![Python](https://img.shields.io/badge/python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-OpenCLIP%20ViT--L%2F14-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![MVTec AD](https://img.shields.io/badge/MVTec_AD-15_categories-red?style=for-the-badge)

| Input | Grad-CAM: where | SHAP: which patches |
|:---:|:---:|:---:|
| <img src="demo_assets/grid-00-bent/original.png" width="230" alt="metal grid with a bent wire"> | <img src="demo_assets/grid-00-bent/heatmap.png" width="230" alt="Grad-CAM heatmap"> | <img src="demo_assets/grid-00-bent/shap.png" width="230" alt="SHAP patch attribution"> |

*"High evidence (score 0.82) for bent in the grid: SHAP highlights the upper-right and Grad-CAM peaks in the upper-left, consistent with assembly alignment or handling variation."*

</div>

## At a glance

| | |
|---|---|
| **Task** | Flag defective products in images and explain the verdict to a quality inspector with no ML background |
| **Accuracy (MVTec AD, 0-shot)** | **84.3% image-level AUROC**, **85.7% pixel-level accuracy** |
| **Model** | Frozen OpenCLIP ViT-L/14 plus three lightweight AdaptCLIP adapters; no CLIP weight is updated |
| **Explanations** | Grad-CAM heatmap, SHAP patch attribution, and a one-sentence natural-language summary |
| **Data needed** | 0 labelled defects; evaluated in 0-, 1- and 4-shot modes (0 to 4 normal reference images) |
| **Demo** | Free Hugging Face Space on CPU: pre-computed results, no GPU and no model download at start-up |

> The Space may be asleep after a period of inactivity. The first visit takes a few seconds to wake it.

## See it work

Open the **[live demo](https://huggingface.co/spaces/AkifJK/xAI_Defect)** to browse wood, metal-grid and transistor samples, each with the three views above plus a plain-English sentence.

<details>
<summary><b>More examples</b></summary>

| Sample | Input | Grad-CAM | SHAP |
|---|:---:|:---:|:---:|
| Wood, color defect | <img src="demo_assets/wood-00-color/original.png" width="170"> | <img src="demo_assets/wood-00-color/heatmap.png" width="170"> | <img src="demo_assets/wood-00-color/shap.png" width="170"> |
| Transistor, bent lead | <img src="demo_assets/transistor-00-bent_lead/original.png" width="170"> | <img src="demo_assets/transistor-00-bent_lead/heatmap.png" width="170"> | <img src="demo_assets/transistor-00-bent_lead/shap.png" width="170"> |
| Grid, broken | <img src="demo_assets/grid-01-broken/original.png" width="170"> | <img src="demo_assets/grid-01-broken/heatmap.png" width="170"> | <img src="demo_assets/grid-01-broken/shap.png" width="170"> |
| Wood, normal (score 0.35, below the 0.40 threshold) | <img src="demo_assets/wood-02-good/original.png" width="170"> | <img src="demo_assets/wood-02-good/heatmap.png" width="170"> | <img src="demo_assets/wood-02-good/shap.png" width="170"> |

</details>

## How it works

```mermaid
flowchart LR
    A["Image + class"] --> B["OpenCLIP ViT-L/14<br/>(frozen)"]
    B --> C["AdaptCLIP adapters<br/>visual · textual · prompt-query"]
    C --> D["Anomaly score<br/>+ pixel score map"]
    D --> E["Grad-CAM<br/>where"]
    D --> F["SHAP<br/>which patches"]
    E --> G["Short explanation<br/>(LLM)"]
    F --> G
```

[AdaptCLIP](https://arxiv.org/abs/2505.09926) adds three small adapters to a frozen CLIP backbone:

| Adapter | Role |
|---|---|
| Visual adapter | Maps patch features into an anomaly-aware space (2-layer MLP) |
| Textual adapter | Learns prompts that describe normal and abnormal states per category |
| Prompt-query adapter | Compares a query against a memory bank of normal reference patches |

Two explainability methods run on top: **Grad-CAM** ([captum](https://captum.ai/)) on the last ViT self-attention layer for a per-pixel saliency map, and **SHAP** ([shap](https://shap.readthedocs.io/)) over image patches to measure which regions drove the score. The top-5 SHAP patches, the anomaly score and the product class go into a structured prompt, and a small instruct LLM (default Qwen2.5-0.5B-Instruct; Mistral-7B with 4-bit loading is optional) writes one sentence. The hosted Space shows pre-computed outputs whose sentences come from a deterministic template, so it needs no LLM at run time.

## Evaluation

Benchmark: [MVTec AD](https://www.kaggle.com/datasets/ipythonx/mvtec-ad), 5,354 images, 15 categories (10 object, 5 texture).

| Metric | Result |
|---|---|
| Image-level AUROC, 0-shot | **84.3%** (design target 85%) |
| Pixel-level accuracy, 0-shot | **85.7%** |

Design targets not yet reported: CPU latency of 3 s or less per 256x256 image, Grad-CAM overlap of at least 60% with the ground-truth mask, SHAP top-5 patch overlap of at least 50%. Evaluation code is in `src/eval/` (`zero_shot.py`, `full_evaluation.py` for 0/1/4-shot AUROC, pixel AUROC and AU-PRO per category).

**Limitations.** Image-level AUROC is just under the 85% target. The bundled demo covers three categories (wood, grid, transistor) and its samples were pre-computed with 32 reference images, so it illustrates the outputs rather than the 0-shot setting. The explanation sentence describes where the evidence is; it does not prove a root cause.

## Run it

```bash
# Demo app (CPU, pre-computed artifacts)
pip install -r requirements.txt
python demo_app.py
```

```bash
# Rebuild the artifacts from MVTec AD (needs the dataset and a GPU, e.g. Colab)
pip install -r requirements-colab.txt
python scripts/export_demo_bundle.py \
  --data_dir /path/to/mvtec_anomaly_detection \
  --output_dir . --categories bottle,cable,tile --max_anomalous 2 --max_normal 1
```

The FastAPI service in `src/api/main.py` exposes `GET /health`, `GET /categories` and `POST /inspect` (image + category in, score, heatmap, SHAP map and explanation out).

```
src/model/   OpenCLIP backbone, AdaptCLIP adapters, memory bank, score maps
src/xai/     Grad-CAM, SHAP patch explainer, LLM explainer
src/eval/    zero-shot and full MVTec evaluation, prompt tuning, unit tests
src/api/     FastAPI service
demo_app.py  Gradio app for the Space (precomputed, no torch import)
```

## Data and references

MVTec AD is licensed CC BY-NC-SA 4.0; this repository ships only a small set of demo artifacts, not the dataset.

1. Gao et al., *Adapting CLIP for Universal Visual Anomaly Detection*, [arXiv 2505.09926](https://arxiv.org/abs/2505.09926), 2025
2. Zhou et al., *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*, ICLR 2024
3. Selvaraju et al., *Grad-CAM*, ICCV 2017
4. Lundberg and Lee, *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017
5. Bergmann et al., *MVTec AD*, CVPR 2019
