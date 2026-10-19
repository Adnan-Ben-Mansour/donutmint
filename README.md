# Donut-MINT

[![Paper](https://img.shields.io/badge/ICDAR_2025_Workshops-paper-b31b1b)](https://doi.org/10.1007/978-3-032-09368-4_16)
[![HAL](https://img.shields.io/badge/ORASIS_2025-HAL-blue)](https://hal.science/hal-05142188)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97-Donut-yellow)](https://huggingface.co/naver-clova-ix/donut-base-finetuned-docvqa)
![Python](https://img.shields.io/badge/python-3.12-blue)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Code for our paper "Interpret, Prune, and Distill Donut : Towards Leightweight VLMs for VQA on Documents".

# Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install rust-just
just setup
```

# Usage

```bash
just run <script> [args]          # runs scripts/<script>.py
just run 2_draw_decomposition --n 32 --batch-size 8
```

# Cite

Please cite our work:

```bibtex
@inproceedings{benmansour2026interpret,
    author    = {Ben Mansour, Adnan and Karine, Ayoub and Naccache, David},
    title     = {Interpret, Prune and Distill Donut: Towards Lightweight VLMs for VQA on Documents},
    booktitle = {Document Analysis and Recognition -- ICDAR 2025 Workshops},
    publisher = {Springer Nature Switzerland},
    pages     = {260--278},
    year      = {2026},
    doi       = {10.1007/978-3-032-09368-4_16}
}
```