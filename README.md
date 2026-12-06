# CTI-RMAS: Recursive Multi-Agent LLMs for Cyber Threat Intelligence

**Building CTI knowledge graphs using recursive multi-agent systems to analyse long reports and tabular data.**
MSc Cybersecurity dissertation, Anglia Ruskin University (2026).

## Overview

- **Architecture:** RecursiveMAS adapted to CTI. Three LLM agents (Qwen2.5-1.5B-Instruct, frozen) exchange **latent states instead of text** through small trainable projection modules (RecursiveLinks) in a closed loop:
  **A1 Prose Analyst → A2 Evidence Critic → A3 Knowledge-Graph Solver → A1**.
- **Result:** entity-extraction Macro-F1 improved by **~36%** over a single-agent latent baseline (0.165 → 0.224) on 164 held-out LLM-TIKG records.
- **Phase 2 proof of concept:** processes 71 real CTI PDF reports. It extracts and normalises tables, detects indicators of compromise (IoCs) and exports a **provenance-aware Neo4j knowledge graph**. In the graph, every table-derived IoC can be traced back to its report, page, table, row and column.
- **Stack:** Python, PyTorch, Hugging Face Transformers, Neo4j, pdfplumber, Scrapy, pandas, CUDA (RTX 3090).

## Results (Phase 1, test set: 164 records)

| Configuration | Entity Macro-F1 | Relation Macro-F1 | Teacher-forced CE loss |
|---|---|---|---|
| Single-agent latent baseline | 0.165 | **0.476** | 7.78 |
| CTI-RMAS, 1 recursion round (R1) | 0.218 | 0.429 | 0.375 |
| CTI-RMAS, 2 recursion rounds (R2) | **0.224** | 0.423 | **0.374** |

The multi-agent system improves entity extraction and fits the reference outputs far better (CE loss). Relation extraction did not improve over the baseline, and the dissertation discusses why. All results come from a single run, so run-to-run variance is unknown. Raw metrics are in [`results/final32/`](results/final32).

## Phase 2: provenance-aware knowledge graph

Three held-out reports (APT29, FIN7, OilRig) were turned into a graph of **304 nodes and 405 relationships**, 321 of which link a CTI table to an indicator.

| Report → table → IoC provenance path | Node types | Relationship types |
|---|---|---|
| ![provenance path](docs/neo4j_provenance_path.png) | ![node counts](docs/neo4j_node_counts.png) | ![relation counts](docs/neo4j_relation_counts.png) |

More figures are in [`docs/`](docs), including the full graph visualisation and the Mantis case study.

## Repository layout

```
src/
    cti_recursive_mas.py   three-agent system; controls the recursive flow
    latent_agent.py        one agent and its latent-thought operations
    recursive_link.py      InnerRecursiveLink and OuterRecursiveLink
    dataset_utils.py       JSONL loading and role-conditioned prompts
scripts/
    prepare_llm_tikg_dataset.py
    train_codes/           train_inner_links.py, train_outer_loop.py
    evaluation_codes/      evaluate_cti_recursive_mas.py, evaluate_single_agent_baseline.py
    cti_hal_Phase_2/       PDF audit, table normalisation, splits, TTP labels,
                           table-aware RecursiveMAS PoC, Neo4j export
    neo4j_codes/           export predictions / validated graph to Neo4j
crawler/                   Scrapy crawler for vendor CTI reports (robots.txt respected)
Smoke_Tests/               component tests: latent agent, link modules, recursive flow
data/processed/            dataset manifests and the report-disjoint split (metadata only)
results/                   metric summaries, graph statistics, Neo4j import script
docs/                      figures
```

## Running the code

**Requirements:** Python 3.14+, an NVIDIA GPU with 24 GB VRAM (an RTX 3090 was used), CUDA 12.6, and about 20 GB of disk space for the base model and checkpoints.

```powershell
uv sync
uv pip install torch==2.13.0+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install transformers==5.13.0 tokenizers==0.22.2
$env:PYTHONPATH = (Get-Location).Path
```

The full package list is in `requirements-backup.txt`. Every script accepts `--help`.

**Datasets (not included, see below).** Place them under `data/external/`:

```
data/external/LLM-TIKG-dataset/entity&relationship.json
data/external/CTI-HAL/reports/
```

**Phase 1, principal experiment:**

```powershell
uv run python -u scripts\prepare_llm_tikg_dataset.py --seed 2026 --output-dir data\processed\llm_tikg_final32
uv run python -u scripts\train_codes\train_inner_links.py --data-dir data\processed\llm_tikg_final32 --output-dir models\final32
uv run python -u scripts\train_codes\train_outer_loop.py --data-dir data\processed\llm_tikg_final32 --models-dir models\final32 --output-dir models\final32 --epochs 1 --latent-steps 8 --max-target-tokens 32
uv run python -u scripts\evaluation_codes\evaluate_single_agent_baseline.py
uv run python -u scripts\evaluation_codes\evaluate_cti_recursive_mas.py --data-dir data\processed\llm_tikg_final32 --models-dir models\final32 --checkpoint models\final32\outer_links_cti_recursive_mas_best.pt --recursion-rounds 2 --output results\final32\predictions_R2.jsonl
```

R1 and R2 are the same trained system evaluated at two recursion depths.

**Phase 2, table-aware proof of concept:**

```powershell
uv run python -u scripts\cti_hal_Phase_2\audit_cti_hal_pdfs.py
uv run python -u scripts\cti_hal_Phase_2\normalize_cti_hal_tables.py
uv run python -u scripts\cti_hal_Phase_2\create_cti_hal_splits.py
uv run python -u scripts\cti_hal_Phase_2\build_cti_hal_report_sequences.py
uv run python -u scripts\cti_hal_Phase_2\build_cti_hal_ttp_labels.py
uv run python -u scripts\cti_hal_Phase_2\run_table_aware_recursive_mas_poc.py
uv run python -u scripts\cti_hal_Phase_2\export_table_aware_poc_neo4j.py
```

The last script writes `nodes.csv`, `relationships.csv`, `import_neo4j.cypher` and `export_summary.json`. Copy the CSVs into a Neo4j database's import folder and run [`results/neo4j_export/import_neo4j.cypher`](results/neo4j_export/import_neo4j.cypher). Example query for the provenance path:

```cypher
MATCH (rep:CTIEntity {kind:'Report'})-[r1:CTI_RELATION]->(t:CTIEntity {kind:'CTITable'})
MATCH (t)-[r2:CTI_RELATION]->(i:CTIEntity {kind:'IoC'})
WHERE r2.table_id = 'apt29__cosmicduke__p15__t1'
RETURN rep, r1, t, r2, i;
```

**Component tests:**

```powershell
uv run python -u Smoke_Tests\test_latent_agent.py
uv run python -u Smoke_Tests\test_recursive_link.py
uv run python -u Smoke_Tests\test_outer_recursive_link.py
uv run python -u Smoke_Tests\test_inner_loop_correct.py
```

Neo4j credentials are read from the environment (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`) or from a local `.env`, which is never committed.

## Reproducibility notes

- The LLM-TIKG partition used seed 2026 (recorded in `data/processed/llm_tikg_final32/manifest.json`). Training and the CTI-HAL report-level split used seed 42.
- The inner-loop training script exposes `--max-source-tokens` (default 384), but this value is not passed to tokenisation. Training therefore ran at the 256-token LatentAgent default.
- Decoding is greedy and deterministic, capped at 128 new tokens.
- The graph export preserves evidence provenance. It does not assert that every IoC candidate is a valid indicator.

## Not included

- **Trained checkpoints** (`models/*.pt`): excluded for size.
- **Base model** `Qwen/Qwen2.5-1.5B-Instruct`: downloaded from Hugging Face on first run.
- **LLM-TIKG dataset** (Hu et al., 2024) and any processed records or predictions derived from it: obtain the dataset from the authors' public repository.
- **CTI-HAL corpus** (Della Penna et al., 2025): 71 third-party CTI report PDFs under their publishers' copyright, plus the text and tables extracted from them. The SHA-256 of every report used is in `data/processed/cti_hal/report_manifest.jsonl`.

## Attribution

The architecture is a CTI-specific adaptation of **RecursiveMAS**: Yang, X. et al. (2026) *Recursive Multi-Agent Systems*, arXiv:2604.25917 ([reference implementation](https://github.com/RecursiveMAS/RecursiveMAS), MIT licence). The role definitions, prompts, dataset handling, training objective, extraction metrics, table normalisation and provenance-aware graph export were written for this project. No code, data or checkpoints from that repository were used.

Datasets:
- Hu, Y., Zou, F., Han, J., Sun, X. and Wang, Y. (2024) 'LLM-TIKG: Threat intelligence knowledge graph construction utilizing large language model', *Computers & Security*, 145, 103999.
- Della Penna, S., Natella, R., Orbinato, V., Parracino, L. and Pianese, L. (2025) 'CTI-HAL: A human-annotated dataset for cyber threat intelligence analysis', WACCO 2025 (IEEE EuroS&P). arXiv:2504.05866.
