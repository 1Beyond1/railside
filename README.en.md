<div align="center">

<img src="docs/assets/logo.png" alt="railside logo" width="88" />

# railside

**Side-View Line-Scan Visual Inspection System for Metro Trains**

*End-to-end engineering framework from raw line-scan camera frames to full-train stitching, piecewise template alignment, per-part defect detection, synchronized dual-pane web review, and MCP agent tooling.*

[简体中文](README.md) · [English](README.en.md) · [Changelog](CHANGELOG.md) · [Security & Compliance](SECURITY.md)

[![CI](https://github.com/1Beyond1/railside/actions/workflows/ci.yml/badge.svg)](https://github.com/1Beyond1/railside/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/1Beyond1/railside?label=release&color=3ebd8b)](https://github.com/1Beyond1/railside/releases)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776ab.svg)](pyproject.toml)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-213%20passed-3ebd8b.svg)](.github/workflows/ci.yml)

<br>

<img src="docs/assets/hero-dual-compare.png" alt="Full 6-Car Synchronized Dual-Pane Real Bogie Inspection vs Standard Template Comparison" width="100%">

<sub>*Anonymized full 6-car real line-scan imagery (499,039 × 4,096 px, 1:1 native pyramid) rendered live in synchronized dual-pane template comparison mode: 546 hand-refined targets across 12 bogies and underframe boxes, 2.41 px ≈ 0.55 mm cross-trip alignment; zero operator, line, or vehicle identifiers.*</sub>

</div>

---

## Key Capabilities

- **One-Command Inspection Pipeline (`railside run`)**: Automates ingest quality control, full-train stitching, geometric `mm/px` calibration, multi-anchor piecewise alignment, hierarchical part matching, SQLite indexing, multi-criteria defect comparison, and HTML report generation.
- **Synchronized Dual-Pane Template Comparison (`railside app`)**: Pairs the inspected trip (top) with the standard reference template train (bottom) via `align.json` piecewise mapping to compensate for speed-induced horizontal stretch. Includes a **live synced crosshair**, **bogie-by-bogie stepper**, **toggleable template outlines**, and a **draggable split divider**.
- **Production Review & Reporting Workflow**: Interactive comparison modal (**Curtain Slider**, **Side-by-Side**, **Hold-to-Flip**, and **Pixel Difference Highlight**), full-part search & filtering, KPI overview dashboard, local manual review tracking, one-click **printable/PDF inspection reports**, and self-contained **read-only offline bundles** (`--export`).
- **30-Second Zero-Data Evaluation (`railside demo`)**: Programmatically synthesizes a privacy-free 3-car dataset (template `T01` + inspected trip `T02` with missing, rotated, displaced, and foreign-object alarms) so reviewers can verify the full pipeline and web UI out of the box.
- **Agent & MCP Integration (`railside agent` / `mcp`)**: Exposes database queries, alarm summaries, and pipeline execution over the Model Context Protocol (`stdio`).

---

## System Architecture

```mermaid
flowchart TB
    subgraph P1["1. Acquisition & Geometry"]
        direction LR
        RAW["Raw Line-Scan Frames 2000×4096"] --> S1["S1 Ingest & QC · ingest"]
        S1 --> S2["S2 Full-Train Stitch · stitch"]
        S2 --> S3["S3 Calibration · calib"]
        S2 --> S4["S4 Template Train · template / label"]
    end

    subgraph P2["2. Cross-Trip Alignment & Inspection"]
        direction LR
        S5["S5 Piecewise Alignment · align"] --> S6["S6 Matching / Segmentation · match / segment"]
        S6 --> S8["S8 Defect Comparison · compare"]
    end

    subgraph P3["3. Storage, Dual-Pane Review & Agent"]
        direction LR
        S7["S7 SQLite Inventory · db / query"]
        S9A["Dual-Pane Template Web UI · app"]
        S9B["Offline HTML / PDF Report · report"]
        S9C["Agent & MCP Server · agent / mcp"]
    end

    S3 --> S5
    S4 --> S5
    S6 --> S7
    S8 --> S9A
    S8 --> S9B
    S7 --> S9A
    S7 --> S9C
```

---

## Interface Showcase

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/modal-curtain-compare.png" alt="Real Speed-Sensor Axle 1:1 Curtain Slider Comparison Modal" width="100%">
      <p align="center"><b>Real Speed-Sensor Axle 1:1 Curtain Slider &amp; Pixel Diff</b><br><sub>Compare standard template (left cyan) vs. inspected trip (right green) via pixel-aligned curtain swipe, side-by-side, hold-to-flip, or live difference highlighting</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/printable-report.png" alt="6-Car Real Printable Inspection Report Preview" width="100%">
      <p align="center"><b>One-Click Printable / PDF Report</b><br><sub>Auto-generated 6-car maintenance report summarizing KPIs, per-car breakdown, side-by-side anomaly crops, and human review verdicts</sub></p>
    </td>
  </tr>
  <tr>
    <td colspan="2" valign="top">
      <img src="docs/assets/dashboard-overview.png" alt="1:1 Native Resolution Deep-Zoom Dual-Pane Verification and Per-Part Metrics" width="100%">
      <p align="center"><b>1:1 Native-Resolution Deep Zoom &amp; Per-Part Quantitative Inspection</b><br><sub>Inspect individual hex bolts and cast-metal surface textures across synchronized panes backed by 0–19 native pyramids, paired with live NCC, millimeter shift, and angle metrics</sub></p>
    </td>
  </tr>
</table>

---

## Standalone Desktop App (Windows Portable · Zero Setup)

Download `Railside-win64.zip` from [GitHub Releases](https://github.com/1Beyond1/railside/releases), extract it, and **double-click `Railside.exe`** to start immediately—**no Python installation, environment setup, or compilation required**:

- **Zero-Data Instant Demo**: On first launch, click **One-Click Synthetic Demo** (`一键运行合成演示`) to generate the 3-car synthetic sample dataset and open the dual-pane inspection viewer in seconds.
- **Drop-In Auto-Discovery & One-Click Batch Run**: Place raw camera frame folders (`1.jpg..N.jpg`) under `数据/原始/`, copy existing `数据/` workspaces (templates and processed trips) into `数据/`, or place `.onnx`/`.pt` weights in `models/`. On startup, `Railside.exe` **automatically scans, displays existing trips, and pre-fills discovered inputs** with a one-click batch-run option; use **Switch Directory** or **Browse** only when overriding paths manually. All imagery remains strictly offline on your machine.
- **Template-First / Optional Model Loading**: Leave weights blank to run full template-based alignment, matching, and defect comparison out of the box; drop a `.onnx` file into `models/` (runs natively via CPU `onnxruntime` without PyTorch) or browse to load a local `.onnx`/`.pt` model (`segment`).

---

## Run from Source · 30-Second Quickstart (No Real Data Needed)

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```bash
# 1. Install core dependencies (lightweight, without optional deep-learning group)
uv sync --no-group dl

# 2. Generate 100% synthetic demo dataset and run full pipeline (~15s)
uv run railside demo

# 3. Launch local dual-pane web viewer (default http://127.0.0.1:8765/)
uv run railside app
```

Run the automated test suite:

```bash
uv run pytest 源码/tests
```

> **Template Matching & Optional Segmentation**: `railside` completes full inspection and defect detection out of the box via template alignment and matching without model weights. When segmentation weights are provided, the portable desktop build runs `.onnx` models natively via `onnxruntime` (no PyTorch required), while source setups can use the optional `dl` group (`ultralytics`) for `.pt` training/inference. No trained model weights are distributed in this repository or its public releases.

---

## Pipeline & CLI Reference

| Stage | Command | Description |
|---|---|---|
| **Ingest & QC** | `railside ingest` | Validates frame sequence, dropped frames, exposure, and blur while keeping raw frames read-only |
| **Stitch** | `railside stitch` | Stitches consecutive frames into per-car panels (`train_panels`), producing `manifest.json` and 1/8 previews |
| **Tiles** | `railside tiles` | Exports overlapping tiles in trip coordinates for labeling, training, and sliding-window inference |
| **Calibration** | `railside calib` | Computes local `mm/px` scale curves from known carbody reference geometry |
| **Template Train** | `railside template` / `label` | Builds frozen-code template trains with alignment anchors and part polygons |
| **Alignment** | `railside align` | Multi-anchor piecewise alignment compensating for speed stretch and vertical shift |
| **Segmentation** | `railside train` / `segment` | Optional multi-scale YOLO-seg dataset generation, training, and inference |
| **Part Matching** | `railside match` | Parent-guided localization, masked NCC matching, and topology fallback |
| **Database** | `railside db` / `query` | Writes normalized SQLite tables supporting per-car, per-bogie, and cross-trip history queries |
| **Comparison** | `railside compare` | Flags missing parts, millimeter displacement, angular rotation (`Δθ`), appearance drift, and foreign objects |
| **HTML Report** | `railside report` | Exports standalone per-trip HTML summary reports with part crops |
| **End-to-End** | `railside run <raw-dir> --trip <id>` | Runs the complete pipeline from raw frames to database and HTML report |
| **Web Viewer** | `railside app [--open] [--export <dir>]` | Launches the FastAPI + OpenSeadragon dual-pane viewer (optionally `--open` browser), or exports a standalone offline bundle |
| **Synthetic Demo** | `railside demo [--out <dir>]` | Generates a 100% synthetic 3-car dataset and executes the entire pipeline end-to-end |
| **Agent / MCP** | `railside agent` / `mcp` | Natural-language CLI inspection agent and MCP `stdio` server (see [agent_mcp.md](源码/railside/agent_mcp.md)) |

---

## Engineering Quality & Layout

- **Automated Verification**: `213` unit, pipeline, ONNX segmentation decode, evaluation, desktop auto-discovery/cross-workspace resolution, and end-to-end demo tests automatically verified on every push via [GitHub Actions CI](.github/workflows/ci.yml).
- **Privacy & Runtime Isolation**: All runtime datasets are strictly isolated under gitignored `数据/` (or `RAILSIDE_DATA`); see [SECURITY.md](SECURITY.md).

```text
railside/
├── .github/workflows/ci.yml   # GitHub Actions automated test workflow
├── 源码/
│   ├── railside/              # Core Python package & FastAPI web application
│   └── tests/                 # 213 automated synthetic tests (no real imagery required)
├── 主数据/                    # Master part-type taxonomy & comparison thresholds (零件类型.csv)
├── docs/assets/               # Anonymized real UI showcase screenshots (no raw datasets or operator info)
├── CHANGELOG.md               # Release history
├── SECURITY.md                # Security & data compliance policy
└── pyproject.toml             # Dependency & build configuration (uv)
```

---

## Data Notice & License

- **Data Ownership**: Real railway/metro imagery belongs exclusively to its respective operators/institutions and is **neither distributed in this repository nor covered by its license**.
- **Open-Source License**: Licensed under **GNU AGPL-3.0** — see [LICENSE](LICENSE). Derivatives, including network-service deployments, must disclose source code under AGPL-3.0.
- **Commercial Licensing**: For closed-source or commercial integration, please contact the author via GitHub.

Copyright © 2026 1Beyond1

<sub>Third-party notice: `源码/railside/app/static/vendor/openseadragon/` bundles OpenSeadragon 6.1.1 under BSD-3-Clause (see [LICENSE.txt](源码/railside/app/static/vendor/openseadragon/LICENSE.txt)).</sub>
