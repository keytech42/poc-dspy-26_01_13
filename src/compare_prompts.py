"""
Compare Baseline vs Optimized Prompts
======================================

This script explicitly shows the difference between the prompt
before and after DSPy optimization, so you can see exactly what
BootstrapFewShot changed.

Usage:
    uv run -m src.compare_prompts
"""

from os import environ
from pathlib import Path
from textwrap import indent

import dspy
from dotenv import load_dotenv

from src.datasets import get_dataset
from src.dspy_optimization_monitoring import MultiHopQA


OPTIMIZED_PROGRAM_PATH = "optimized_multihop_program.json"

SEPARATOR = "=" * 80
THIN_SEP = "-" * 80


def extract_prompt_from_history(lm: dspy.LM) -> str:
    """Extract the most recent prompt sent to the LLM from its history."""
    if not lm.history:
        return "(no history recorded)"

    last_call = lm.history[-1]
    messages = last_call.get("messages", [])

    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")
        parts.append(f"[{role}]\n{content}")

    return "\n\n".join(parts)


def extract_response_from_history(lm: dspy.LM) -> str:
    """Extract the most recent LLM response from its history."""
    if not lm.history:
        return "(no history recorded)"

    last_call = lm.history[-1]
    outputs = last_call.get("outputs", [])

    if outputs:
        return outputs[0].get("text", str(outputs[0]))

    response = last_call.get("response", {})
    if isinstance(response, dict):
        choices = response.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", str(response))
    return str(response)


def main():
    print(f"\n{SEPARATOR}")
    print("  Baseline vs Optimized Prompt Comparison")
    print(SEPARATOR)

    # --- Check that optimized program file exists ---
    if not Path(OPTIMIZED_PROGRAM_PATH).exists():
        print(
            f"\n❌  Optimized program not found at '{OPTIMIZED_PROGRAM_PATH}'.\n"
            "   Run the main script first:\n"
            "     uv run -m src.dspy_optimization_monitoring\n"
        )
        return

    # --- Configure LM ---
    load_dotenv()
    lm = dspy.LM(
        model="anthropic/claude-3-haiku-20240307",
        api_key=environ.get("ANTHROPIC_API_KEY"),
    )
    dspy.configure(lm=lm)

    # --- Pick a sample from the dev set ---
    _, devset, _ = get_dataset("multihop")
    sample = devset[0]

    input_fields = {k: v for k, v in sample.items() if k in sample.inputs()}
    expected_answer = sample.get("answer", "N/A")

    print(f"\n{THIN_SEP}")
    print("  INPUT")
    print(THIN_SEP)
    for key, value in input_fields.items():
        print(f"  {key}: {value}")
    print(f"  expected answer: {expected_answer}")

    # =====================================================================
    # BASELINE — no optimization, no demos
    # =====================================================================
    baseline_program = MultiHopQA()

    lm.history.clear()
    baseline_pred = baseline_program(**input_fields)
    baseline_prompt = extract_prompt_from_history(lm)
    baseline_answer = getattr(baseline_pred, "answer", str(baseline_pred))

    # =====================================================================
    # OPTIMIZED — loaded from saved file
    # =====================================================================
    optimized_program = MultiHopQA()
    optimized_program.load(OPTIMIZED_PROGRAM_PATH)

    lm.history.clear()
    optimized_pred = optimized_program(**input_fields)
    optimized_prompt = extract_prompt_from_history(lm)
    optimized_answer = getattr(optimized_pred, "answer", str(optimized_pred))

    # =====================================================================
    # Display comparison
    # =====================================================================

    print(f"\n\n{'#' * 80}")
    print(f"{'#' * 80}")
    print("  BASELINE PROMPT  (no optimization)")
    print(f"{'#' * 80}")
    print(f"{'#' * 80}\n")
    print(baseline_prompt)