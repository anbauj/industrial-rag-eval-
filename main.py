"""
Main CLI entrypoint for Industrial Agentic RAG, Multi-Agent SQL Function Calling,
OpenTelemetry FinOps Tracer, and Continuous Evaluation Suite.
"""

import os
import sys

# Ensure root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rag_engine import IndustrialRAGEngine
from src.agents import SemanticKernelAgentOrchestrator
from src.telemetry import OpenTelemetryFinOpsTracer, EntraIDAuthValidator
from evals.eval_suite import run_full_eval_suite

DOC_PATH = os.path.join(PROJECT_ROOT, "data", "steel_plant_sop.md")


def main():
    print("=" * 84)
    print("   NORTHWIND STEEL (FICTIONAL) INDUSTRIAL AGENTIC RAG, SQL FUNCTION CALLING & FINOPS PLATFORM  ")
    print("   Stack: Semantic Kernel | Azure AI Search | OpenTelemetry | Entra ID | Evals   ")
    print("=" * 84)

    # 1. Verify Entra ID JWT Bearer Authentication
    print("\n[+] Verifying Microsoft Entra ID JWT Bearer Token & RBAC Policy...")
    token_header = "Bearer eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiIsImtpZCI6IkFSLUVOVFJBLTAxIn0.PLANT_OPERATOR_RBAC"
    auth_res = EntraIDAuthValidator.verify_bearer_token(token_header, required_role="AgentExecutor")
    print(f"  * Authenticated Principal: {auth_res['claims']['sub']} ({auth_res['claims']['name']})")
    print(f"  * Granted Entra Roles:     {auth_res['claims']['roles']}")
    print(f"  * Tenant ID:               {auth_res['claims']['tenant_id']}")

    # 2. Initialize Engine & Multi-Agent Orchestrator
    print("\n[+] Initializing Hybrid Vector Index & Governed SQL Plant Database...")
    engine = IndustrialRAGEngine(DOC_PATH)
    tracer = OpenTelemetryFinOpsTracer(max_token_budget_per_run=4000)
    orchestrator = SemanticKernelAgentOrchestrator(engine, tracer)

    # 3. Execute Autonomous Multi-Agent Workflow
    agent_goal = "Diagnose BF-04 tuyere water leak, check spare copper tuyere inventory, and dispatch emergency work order."
    print(f"\n[+] Executing Autonomous Multi-Agent Workflow:")
    print(f"    Goal: \"{agent_goal}\"")
    workflow_res = orchestrator.execute_agentic_workflow(agent_goal)

    print("\n[+] Multi-Agent Function Calling Execution Summary:")
    print(workflow_res["executive_synthesis"])

    print("\n[+] OpenTelemetry Distributed Trace & FinOps Cost Ledger:")
    tel = workflow_res["telemetry"]
    print(f"  * Trace ID: {tel['trace_id']} | Status: {tel['status']}")
    print(f"  * Total Tokens: {tel['total_tokens']} / {tracer.max_token_budget} ({tel['budget_utilization_pct']}% of budget)")
    print(f"  * Total FinOps Cost: ${tel['total_cost_usd']:.6f} USD | Total Latency: {tel['total_latency_ms']:.2f} ms")
    print("  * Span Breakdown:")
    for sp in tel["spans"]:
        print(f"    - [{sp['span_id']}] {sp['agent_name']} -> {sp['operation']} "
              f"({sp['latency_ms']} ms | {sp['gen_ai.usage.total_tokens']} tokens | ${sp['finops.cost_usd']:.6f})")

    # 4. Run Automated Continuous Evaluation Suite
    print("\n" + "=" * 84)
    print("[+] Launching Automated Continuous Evaluation & Red-Teaming Suite...")
    run_full_eval_suite(engine)


if __name__ == "__main__":
    main()
