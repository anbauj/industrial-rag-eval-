"""
OpenTelemetry & Azure Application Insights LLM Observability & FinOps Tracer.
Tracks:
- Distributed Span IDs & Parent-Child Agent Handoffs
- Per-Agent Latency (ms)
- Prompt vs. Completion Token Consumption
- Real-Time FinOps Dollar Cost Calculation & Token Budget Guardrails
"""

import uuid
import time
from typing import Dict, Any, List


class OpenTelemetryFinOpsTracer:
    """
    Implements OpenTelemetry GenAI semantic conventions (gen_ai.usage.input_tokens,
    gen_ai.usage.output_tokens, gen_ai.client.operation.duration) and FinOps cost management.
    """
    # Azure OpenAI GPT-4o enterprise pricing per 1,000 tokens
    COST_PER_1K_PROMPT_USD = 0.0025
    COST_PER_1K_COMPLETION_USD = 0.0100

    def __init__(self, max_token_budget_per_run: int = 4000):
        self.max_token_budget = max_token_budget_per_run
        self.active_traces: Dict[str, Dict[str, Any]] = {}
        self.completed_traces: List[Dict[str, Any]] = []

    def start_trace(self, operation_name: str) -> str:
        trace_id = f"otel-trace-{uuid.uuid4().hex[:12]}"
        self.active_traces[trace_id] = {
            "trace_id": trace_id,
            "operation_name": operation_name,
            "start_time": time.time(),
            "spans": [],
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_latency_ms": 0.0,
            "total_cost_usd": 0.0,
            "budget_exceeded": False
        }
        return trace_id

    def record_span(
        self,
        trace_id: str,
        agent_name: str,
        tool_or_action: str,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int
    ) -> Dict[str, Any]:
        if trace_id not in self.active_traces:
            raise ValueError(f"Trace {trace_id} not found.")

        trace = self.active_traces[trace_id]
        span_id = f"span-{uuid.uuid4().hex[:8]}"

        span_cost = (
            (prompt_tokens / 1000.0) * self.COST_PER_1K_PROMPT_USD +
            (completion_tokens / 1000.0) * self.COST_PER_1K_COMPLETION_USD
        )

        span_data = {
            "span_id": span_id,
            "agent_name": agent_name,
            "operation": tool_or_action,
            "latency_ms": round(latency_ms, 2),
            "gen_ai.usage.input_tokens": prompt_tokens,
            "gen_ai.usage.output_tokens": completion_tokens,
            "gen_ai.usage.total_tokens": prompt_tokens + completion_tokens,
            "finops.cost_usd": round(span_cost, 6)
        }

        trace["spans"].append(span_data)
        trace["total_prompt_tokens"] += prompt_tokens
        trace["total_completion_tokens"] += completion_tokens
        trace["total_latency_ms"] = round(trace["total_latency_ms"] + latency_ms, 2)
        trace["total_cost_usd"] = round(trace["total_cost_usd"] + span_cost, 6)

        total_tokens = trace["total_prompt_tokens"] + trace["total_completion_tokens"]
        if total_tokens > self.max_token_budget:
            trace["budget_exceeded"] = True

        return span_data

    def end_trace(self, trace_id: str, status: str = "OK") -> Dict[str, Any]:
        if trace_id not in self.active_traces:
            raise ValueError(f"Trace {trace_id} not found.")

        trace = self.active_traces.pop(trace_id)
        trace["status"] = status
        trace["total_tokens"] = trace["total_prompt_tokens"] + trace["total_completion_tokens"]
        trace["budget_utilization_pct"] = round((trace["total_tokens"] / self.max_token_budget) * 100, 2)
        self.completed_traces.append(trace)
        return trace


class EntraIDAuthValidator:
    """
    Simulates Microsoft Entra ID (Azure AD) JWT Bearer Token & RBAC Policy Validation
    for Azure API Management (APIM) and Enterprise Agent Endpoints.
    """
    VALID_TOKENS = {
        "eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiIsImtpZCI6IkFSLUVOVFJBLTAxIn0.PLANT_OPERATOR_RBAC": {
            "sub": "emp-88412@northwind-steel.example",
            "name": "Senior Blast Furnace Controller",
            "roles": ["PlantOperator", "AgentExecutor", "SOPReader"],
            "tenant_id": "am-global-tenant-9941-eu"
        },
        "eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiIsImtpZCI6IkFSLUVOVFJBLTAyIn0.READ_ONLY_AUDITOR": {
            "sub": "auditor-104@northwind-steel.example",
            "name": "Compliance Auditor",
            "roles": ["SOPReader"],
            "tenant_id": "am-global-tenant-9941-eu"
        }
    }

    @classmethod
    def verify_bearer_token(cls, auth_header: str, required_role: str = "AgentExecutor") -> Dict[str, Any]:
        if not auth_header or not auth_header.startswith("Bearer "):
            return {
                "authenticated": False,
                "http_status": 401,
                "error": "Missing or malformed Microsoft Entra ID Bearer token."
            }

        token = auth_header.replace("Bearer ", "").strip()
        claims = cls.VALID_TOKENS.get(token)
        if not claims:
            return {
                "authenticated": False,
                "http_status": 401,
                "error": "Invalid signature or expired Entra ID JWT token."
            }

        if required_role not in claims["roles"]:
            return {
                "authenticated": False,
                "http_status": 403,
                "error": f"Entra ID RBAC Access Denied: Principal '{claims['sub']}' lacks required role '{required_role}'.",
                "claims": claims
            }

        return {
            "authenticated": True,
            "http_status": 200,
            "claims": claims
        }
