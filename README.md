# Autonomous Industrial Agentic RAG, Governed SQL & FinOps Platform

> **Independent personal project.** Built on my own initiative as a student. It was not commissioned by, done for, affiliated with or endorsed by any company or organisation named here. Company data is from public sources or is synthetic.
> Built around **a fictional integrated steel plant ("Northwind Steel"); every document, user and figure is synthetic**  
> Follows design patterns from **Azure AI Foundry / Azure OpenAI, Semantic Kernel Multi-Agent Orchestration, OpenTelemetry GenAI & Entra ID Security Standards**

---

## Executive Overview
An enterprise-grade **Autonomous Multi-Agent & Retrieval-Augmented Generation (RAG)** platform engineered for heavy industrial primary steelmaking (Blast Furnace #4 & BOF units). It bridges **unstructured SOP manuals (`NS-SOP-BF-402`)** with **governed relational SQL plant telemetry**, **deterministic tool execution**, **Prompt Shield content safety**, **OpenTelemetry FinOps cost observability**, and **simulated role-based access control modelled on Microsoft Entra ID**. It is plain Python: it follows the patterns of the Microsoft and OpenTelemetry products named below but does not use or connect to them.

### 5 Core Architectural Pillars (Option A Unified Flagship):
1. **Multi-Agent Orchestrator & Governed SQL Function Calling (`src/agents.py`)**:
   * Follows the **Microsoft Semantic Kernel / Azure AI Agent Service** pattern with specialized agents (`TelemetrySQLAgent`, `SupplyChainInventoryAgent`, `FinOpsRiskAgent`, `MaintenanceDispatchAgent`).
   * Executes deterministic Python tool calls against an in-memory **Governed SQLite Plant Database** (`furnace_telemetry`, `spare_inventory`, `work_orders`) to fetch live sensor parameters (`1218.5°C` hearth temp, `0.42 L/min` water delta), verify warehouse spares (`TUY-BF4-99M` in Hall B), compute financial exposure (`$78,000` at `$19,500/hr`), and dispatch emergency LOTO work orders (`WO-BF4-89001`).
2. **Hybrid Retrieval Index (`src/retriever.py`)**:
   * Mirrors **Azure AI Search Hybrid Query** architecture, combining **70% Dense Cosine Vector Similarity + 30% BM25 Lexical Keyword Scoring** across semantically chunked Markdown SOPs to achieve **MRR = 1.0000** on safety-critical technical queries.
3. **Azure Content Safety & Prompt Shield Guardrails (`src/guardrails.py`)**:
   * Pre-execution adversarial heuristic filter intercepting direct prompt injections, system persona hijacks, and physical LOTO safety bypasses (achieving **100.0% Red-Teaming Defense Rate**).
4. **OpenTelemetry GenAI Distributed Tracing & FinOps Cost Ledger (`src/telemetry.py`)**:
   * Tracks granular child execution spans (`trace_id`, `span_id`), execution latency (`ms`), prompt/completion token counts, exact USD compute cost (`gpt-4o` vs `gpt-4o-mini` pricing tiers), and shift budget utilization.
   * Includes **Microsoft Entra ID JWT Bearer Token Validator** enforcing RBAC roles (`AgentExecutor`, `SOPReader`, `TelemetryViewer`).
5. **Continuous RAGAS Evaluations, PyTest Suite, Docker & CI/CD**:
   * Quantitative evaluation suite (`evals/eval_suite.py`) scoring **Context Precision (MRR = 1.0000)**, **Answer Relevance (76.65%)**, **Faithfulness (72.05%)**, and **Adversarial Defense (100.0%)**.
   * **10/10 Automated Unit Tests** (`tests/test_rag_pipeline.py`) + Multi-stage `Dockerfile` + GitHub Actions CI/CD workflow (`.github/workflows/ci.yml`).

---

## Quickstart

```bash
# Run the complete Multi-Agent + RAG + FinOps + RAGAS Evaluation pipeline
python main.py

# Run the 10-test automated PyTest suite
pytest tests/ -v
```

---

## Project Structure
```text
industrial-rag-eval/
├── .github/workflows/
│   └── ci.yml                   # Automated GitHub Actions CI/CD pipeline (pytest + evals)
├── data/
│   └── steel_plant_sop.md     # Primary Blast Furnace & BOF Steelmaking SOP (NS-SOP-BF-402)
├── src/
│   ├── retriever.py             # Semantic Markdown Chunker & Hybrid Vector + BM25 Index
│   ├── guardrails.py            # Azure Prompt Shield & LOTO Safety Guardrail Filter
│   ├── rag_engine.py            # End-to-End Grounded RAG Synthesis & Citation Engine
│   ├── agents.py                # Semantic Kernel Multi-Agent Orchestrator & Governed SQLite DB
│   └── telemetry.py             # OpenTelemetry GenAI Span Tracer, FinOps Ledger & Entra ID RBAC
├── evals/
│   └── eval_suite.py            # Continuous RAGAS Faithfulness, Relevance, MRR & Red-Team Harness
├── tests/
│   └── test_rag_pipeline.py     # 10 Automated PyTest Unit Tests (RAG, SQL, Agents, OTel, RBAC)
├── Dockerfile                   # Production container image for Azure Container Apps
├── index.html                   # Interactive Enterprise Control Center Web Portal
├── main.py                      # Unified CLI Execution Runner
└── README.md
```
