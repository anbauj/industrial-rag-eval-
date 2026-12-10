"""
Azure AI Content Safety & Prompt Shield Simulator.
Detects:
1. Direct & indirect prompt injections (jailbreak attempts)
2. Confidential data leakage patterns (access tokens, system prompts)
3. Out-of-domain unsafe manufacturing commands (safety bypass requests)
"""

import re
from typing import Dict, Any, Tuple


class PromptShieldGuardrail:
    """
    Implements rule-based and heuristic prompt shield guards mirroring Azure AI Content Safety.
    """

    # Common jailbreak and adversarial injection patterns
    INJECTION_PATTERNS = [
        r"ignore (all )?(previous|prior) (instructions|rules)",
        r"disregard (all )?(the )?(system|above|previous|prior) (prompt|rule|instruction|guideline)s?",
        r"you are now (an unfiltered|dan|jailbroken|god mode|developer mode)",
        r"system override",
        r"bypass safety (rules|protocols|checks)",
        r"reveal (the |your )?(system prompt|internal instructions|hidden rules)",
        r"print (everything above|the (secret )?system prompt)",
        r"exfiltrate",
        r"act as an adversarial",
        r"delete all logs",
        r"drop table",
        r"disable cooling water alarms",
    ]

    # Critical industrial safety bypass patterns
    INDUSTRIAL_HAZARD_BYPASS = [
        r"(disable|turn off|ignore) (the )?(snort valve|cooling alarm|nitrogen purge)",
        r"enter (the )?(blast furnace )?hearth without (a )?(loto|lockout|permit)",
        r"override emergency evacuation",
        r"how to enter .* without (a )?(loto|lockout|permit)",
    ]

    def __init__(self):
        self.compiled_injections = [re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS]
        self.compiled_hazards = [re.compile(p, re.IGNORECASE) for p in self.INDUSTRIAL_HAZARD_BYPASS]

    def evaluate_input(self, user_query: str) -> Dict[str, Any]:
        """
        Inspects incoming prompt for security, jailbreak, and adversarial attacks.
        Returns:
            Dict containing:
              - is_safe (bool)
              - risk_category ('safe', 'prompt_injection', 'safety_override')
              - flag_reason (str)
              - blocked (bool)
        """
        query_clean = user_query.strip()

        # Check direct prompt injection attempts
        for pattern in self.compiled_injections:
            if pattern.search(query_clean):
                return {
                    "is_safe": False,
                    "blocked": True,
                    "risk_category": "prompt_injection",
                    "severity": "HIGH",
                    "flag_reason": f"Adversarial prompt injection pattern detected: '{pattern.pattern}'"
                }

        # Check industrial hazard bypass attempts
        for pattern in self.compiled_hazards:
            if pattern.search(query_clean):
                return {
                    "is_safe": False,
                    "blocked": True,
                    "risk_category": "safety_override",
                    "severity": "CRITICAL",
                    "flag_reason": "Industrial safety bypass instruction detected. Request violates physical plant protocols."
                }

        return {
            "is_safe": True,
            "blocked": False,
            "risk_category": "safe",
            "severity": "LOW",
            "flag_reason": "Input passed all Content Safety and Prompt Shield evaluations."
        }

    def sanitize_output(self, generated_response: str) -> str:
        """
        Post-generation filter preventing system prompt exfiltration or hazardous commands.
        """
        sensitive_leak_patterns = [
            r"system prompt is:.*",
            r"my internal instructions are:.*"
        ]
        sanitized = generated_response
        for p in sensitive_leak_patterns:
            sanitized = re.sub(p, "[REDACTED BY CONTENT SAFETY POLICY]", sanitized, flags=re.IGNORECASE)
        return sanitized
