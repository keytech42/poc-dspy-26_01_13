"""
DSPy Prompt Optimization Monitoring Example
============================================

This example demonstrates how to monitor the prompt optimization process
in DSPy using MLflow autologging. MLflow tracks optimizer parameters,
program states, datasets, performance progression, and execution traces.

Requirements:
    pip install dspy mlflow

Usage:
    1. Start MLflow server: mlflow server --host 0.0.0.0 --port 5001
    2. Run this script: python dspy_optimization_monitoring.py
    3. View results: Open http://localhost:5001 in browser
"""

from os import environ
from pathlib import Path
from typing import Any, Literal

import dspy
import mlflow
from dotenv import load_dotenv

from src.datasets import get_dataset, print_dataset_info

# =============================================================================
# STEP 1: Enable MLflow Autologging for DSPy
# =============================================================================
# This is the key step for monitoring! MLflow will automatically track:
# - Optimizer Parameters (num examples, candidates, config settings)
# - Program States (initial, optimized, intermediate instructions)
# - Datasets (training and evaluation sets)
# - Performance Progression (metric changes at each evaluation step)
# - Traces (program execution, model responses, intermediate prompts)

mlflow.dspy.autolog(  # type: ignore
    log_compiles=True,  # Track the optimization process
    log_evals=True,  # Track evaluation results
    log_traces=True,  # Track traces from module executions
    log_traces_from_compile=True,  # Track program traces during optimization
)

# Configure MLflow tracking
mlflow.set_tracking_uri("http://localhost:5001")  # Local MLflow server
mlflow.set_experiment("DSPy-Prompt-Optimization-Demo")


# =============================================================================
# Helper: Format LLM Messages into Readable Text
# =============================================================================
def format_prompt_messages(messages: list[dict[str, str]]) -> str:
    """Format LLM message history into readable text for comparison."""
    lines = []
    for msg in messages:
        lines.append(f"[{msg['role'].upper()}]")
        lines.append(msg["content"])
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# STEP 2: Define a Simple Metric Function
# =============================================================================
def flexible_metric(example: dspy.Example, prediction: Any, trace=None) -> float:
    """
    A flexible metric that handles various answer formats.

    This metric is more lenient than exact match but stricter than simple containment.
    It checks if key words from the expected answer appear in the prediction.
    """
    expected = str(example.get("answer", "")).lower().strip()
    predicted = str(getattr(prediction, "answer", "")).lower().strip()

    # Normalize whitespace and punctuation
    import re

    expected_clean = re.sub(r"[^\w\s]", "", expected)
    predicted_clean = re.sub(r"[^\w\s]", "", predicted)

    # Split into words
    expected_words = set(expected_clean.split())
    predicted_words = set(predicted_clean.split())

    # For short answers (1-3 words), require all words to match
    if len(expected_words) <= 3:
        if expected_words.issubset(predicted_words):
            return 1.0
        # Also check simple containment as fallback
        if expected in predicted or predicted in expected:
            return 1.0
        return 0.0

    # For longer answers, require at least 60% word overlap
    if len(expected_words) == 0:
        return 0.0

    overlap = len(expected_words.intersection(predicted_words))
    overlap_ratio = overlap / len(expected_words)

    if overlap_ratio >= 0.6:
        return 1.0
    return 0.0


# =============================================================================
# STEP 3: Define Flexible DSPy Programs for Different Tasks
# =============================================================================
class MultiHopQA(dspy.Module):
    """Question-answering module for multi-hop reasoning with context."""

    def __init__(self):
        super().__init__()
        self.generate_answer = dspy.ChainOfThought("context, question -> answer")

    def forward(self, context: str, question: str):
        return self.generate_answer(context=context, question=question)


class MathSolver(dspy.Module):
    """Math word problem solver."""

    def __init__(self):
        super().__init__()
        self.generate_answer = dspy.ChainOfThought("question -> answer")

    def forward(self, question: str):
        return self.generate_answer(question=question)


class SentimentClassifier(dspy.Module):
    """Contextual sentiment analysis classifier."""

    def __init__(self):
        super().__init__()
        self.generate_answer = dspy.ChainOfThought("text -> answer")

    def forward(self, text: str):
        return self.generate_answer(text=text)


class ReadingComprehension(dspy.Module):
    """Reading comprehension with inference."""

    def __init__(self):
        super().__init__()
        self.generate_answer = dspy.ChainOfThought("passage, question -> answer")

    def forward(self, passage: str, question: str):
        return self.generate_answer(passage=passage, question=question)


def get_program_for_dataset(dataset_type: str) -> dspy.Module:
    """Get the appropriate DSPy program for a dataset type."""
    programs = {
        "multihop": MultiHopQA,
        "math": MathSolver,
        "sentiment": SentimentClassifier,
        "reading": ReadingComprehension,
    }

    if dataset_type not in programs:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    return programs[dataset_type]()


# =============================================================================
# STEP 5: Run Optimization with Monitoring
# =============================================================================
def run_optimization_with_monitoring(
    dataset_type: Literal["multihop", "math", "sentiment", "reading"] = "multihop",
):
    """
    Main function that runs the optimization process with full MLflow tracking.

    Args:
        dataset_type: Type of dataset to use ("multihop", "math", "sentiment", "reading")
    """
    print("=" * 70)
    print("DSPy Prompt Optimization with MLflow Monitoring")
    print("=" * 70)

    # Configure language model (using a placeholder - replace with your actual LM)
    # Options: openai/gpt-4o-mini, anthropic/claude-3-haiku, etc.
    try:
        load_dotenv()
        lm = dspy.LM(
            model="anthropic/claude-haiku-4-5-20251001",
            # model="anthropic/claude-3-haiku-20240307",
            api_key=environ.get("ANTHROPIC_API_KEY"),
        )
        dspy.configure(lm=lm)
    except Exception as e:
        print(f"\n⚠️  Note: Could not configure LM: {e}")
        print("   This example requires a valid API key for the chosen model.")
        print(
            "   Set `<provider>_API_KEY` environment variable or use another provider.\n"
        )
        return

    # Load challenging dataset
    print(f"\n📊 Loading dataset: {dataset_type}...")
    trainset, devset, description = get_dataset(dataset_type)
    print_dataset_info(trainset, devset, description)

    # Create the appropriate program for the dataset
    print(f"\n🔧 Creating DSPy program for {dataset_type}...")
    program = get_program_for_dataset(dataset_type)

    # Start MLflow run for tracking
    with mlflow.start_run(run_name="simple-qa-optimization"):
        # Log custom parameters
        mlflow.log_param("dataset_type", dataset_type)
        mlflow.log_param("dataset_size", len(trainset))
        mlflow.log_param("optimizer_type", "MIPROv2")

        # =================================================================
        # MIPROv2 Optimizer — rewrites instructions + selects demos
        # =================================================================
        print("\n🚀 Running MIPROv2 optimization...")
        print("   (MLflow is automatically tracking this process)")

        from dspy.teleprompt import MIPROv2

        optimizer = MIPROv2(
            metric=flexible_metric,
            auto="light",  # Options: light, medium, heavy
        )

        # Compile (optimize) the program - MLflow tracks this automatically!
        optimized_program = optimizer.compile(
            program.deepcopy(),
            trainset=trainset,
            max_bootstrapped_demos=3,
            max_labeled_demos=3,
        )

        # =================================================================
        # Evaluate the optimized program
        # =================================================================
        print("\n📈 Evaluating optimized program...")
        print("   Testing on development set...")

        from dspy import Evaluate

        # Evaluate baseline performance inside a nested run
        print("\n   Baseline evaluation (before optimization):")
        baseline_program = get_program_for_dataset(dataset_type)
        baseline_filename = f"baseline_{dataset_type}_program.json"
        baseline_program.save(baseline_filename)
        baseline_score = 0.0
        with mlflow.start_run(run_name="baseline-evaluation", nested=True):
            mlflow.set_tag("evaluation_phase", "baseline")
            baseline_evaluator = Evaluate(
                devset=devset,
                metric=flexible_metric,
                num_threads=1,
                display_progress=True,
            )
            baseline_result = baseline_evaluator(baseline_program)
            baseline_score = (
                baseline_result.score / 100
            )  # Evaluator returns percentage, convert to decimal
            mlflow.log_metric("accuracy", baseline_score * 100)
        print(f"   Baseline accuracy: {baseline_score:.2%}")

        # Evaluate optimized performance inside a nested run
        print("\n   Optimized evaluation (after optimization):")
        score = 0.0
        with mlflow.start_run(run_name="optimized-evaluation", nested=True):
            mlflow.set_tag("evaluation_phase", "optimized")
            evaluator = Evaluate(
                devset=devset,
                metric=flexible_metric,
                num_threads=1,
                display_progress=True,
            )
            result = evaluator(optimized_program)
            score = (
                result.score / 100
            )  # Evaluator returns percentage, convert to decimal
            mlflow.log_metric("accuracy", score * 100)

        # Calculate improvement
        improvement = score - baseline_score
        improvement_pct = (
            (improvement / baseline_score * 100) if baseline_score > 0 else 0
        )

        # Log final metrics (convert back to percentage for MLflow)
        mlflow.log_metric("baseline_accuracy", baseline_score * 100)
        mlflow.log_metric("final_accuracy", score * 100)
        mlflow.log_metric("improvement", improvement * 100)
        mlflow.log_metric("improvement_percent", improvement_pct)

        print("\n" + "=" * 70)
        print("✅ Optimization Complete!")
        print("=" * 70)
        print(f"   Baseline accuracy:  {baseline_score:.2%}")
        print(f"   Optimized accuracy: {score:.2%}")
        print(f"   Improvement:        {improvement:+.2%} ({improvement_pct:+.1f}%)")
        print("=" * 70)

        # Save program configs (JSON)
        saved_filename = f"optimized_{dataset_type}_program.json"
        optimized_program.save(saved_filename)
        mlflow.log_artifact(baseline_filename)
        mlflow.log_artifact(saved_filename)

        # =================================================================
        # Extract actual prompts — decomposed into 3 parts:
        #   1. test_question.txt  — shared benchmark (identical)
        #   2. instruction_{baseline,optimized}.txt — what MIPROv2 rewrites
        #   3. demos_{baseline,optimized}.txt — few-shot examples added
        # =================================================================
        print("\n📝 Extracting prompts for comparison...")

        comparison_dir = Path(f"prompt_comparison_{dataset_type}")
        comparison_dir.mkdir(exist_ok=True)

        sample = devset[0]
        sample_inputs = {k: sample[k] for k in sample.inputs()}

        # Run both programs on the SAME question to capture prompts
        baseline_program(**sample_inputs)
        baseline_messages = dspy.settings.lm.history[-1]["messages"]

        optimized_program(**sample_inputs)
        optimized_messages = dspy.settings.lm.history[-1]["messages"]

        # --- 1. Shared test question (last USER message, identical in both) ---
        test_question_path = comparison_dir / "test_question.txt"
        with open(test_question_path, "w") as f:
            f.write(
                "# Shared benchmark question (identical for baseline and optimized)\n\n"
            )
            f.write(baseline_messages[-1]["content"] + "\n")

        # --- 2. System instructions (what MIPROv2 rewrites) ---
        baseline_instr_path = comparison_dir / "instruction_baseline.txt"
        optimized_instr_path = comparison_dir / "instruction_optimized.txt"
        with open(baseline_instr_path, "w") as f:
            f.write(baseline_messages[0]["content"] + "\n")
        with open(optimized_instr_path, "w") as f:
            f.write(optimized_messages[0]["content"] + "\n")

        # --- 3. Few-shot demos (middle messages between system and test question) ---
        baseline_demos = baseline_messages[1:-1]  # empty for baseline
        optimized_demos = optimized_messages[1:-1]  # USER/ASSISTANT pairs

        baseline_demos_path = comparison_dir / "demos_baseline.txt"
        optimized_demos_path = comparison_dir / "demos_optimized.txt"
        with open(baseline_demos_path, "w") as f:
            if not baseline_demos:
                f.write("# No demos (baseline has no few-shot examples)\n")
            else:
                f.write(format_prompt_messages(baseline_demos))
        with open(optimized_demos_path, "w") as f:
            if not optimized_demos:
                f.write("# No demos\n")
            else:
                f.write(format_prompt_messages(optimized_demos))

        # --- 4. Results comparison for ALL dev set questions ---
        print("\n📊 Comparing answers for all dev set questions...")

        results_path = comparison_dir / "results_comparison.txt"
        with open(results_path, "w") as f:
            f.write("=" * 90 + "\n")
            f.write("RESULTS COMPARISON: Baseline vs Optimized\n")
            f.write("=" * 90 + "\n\n")

            baseline_correct = 0
            optimized_correct = 0

            for i, example in enumerate(devset):
                inputs = {k: example[k] for k in example.inputs()}
                expected = str(example.answer)

                baseline_pred = baseline_program(**inputs)
                baseline_answer = str(getattr(baseline_pred, "answer", ""))

                optimized_pred = optimized_program(**inputs)
                optimized_answer = str(getattr(optimized_pred, "answer", ""))

                baseline_score = flexible_metric(example, baseline_pred)
                optimized_score = flexible_metric(example, optimized_pred)

                baseline_correct += baseline_score
                optimized_correct += optimized_score

                # Mark correct/incorrect
                b_mark = "✅" if baseline_score == 1.0 else "❌"
                o_mark = "✅" if optimized_score == 1.0 else "❌"

                # Show improvement status
                if optimized_score > baseline_score:
                    status = "📈 IMPROVED"
                elif optimized_score < baseline_score:
                    status = "📉 REGRESSED"
                elif optimized_score == 1.0:
                    status = "✅ BOTH CORRECT"
                else:
                    status = "❌ BOTH WRONG"

                f.write(f"--- Q{i + 1} [{status}] ---\n")

                # Write question inputs
                for k, v in inputs.items():
                    f.write(f"  {k}: {v}\n")

                f.write(f"\n  Expected:  {expected}\n")
                f.write(f"  Baseline:  {b_mark} {baseline_answer}\n")
                f.write(f"  Optimized: {o_mark} {optimized_answer}\n")
                f.write("\n")

            # Summary
            total = len(devset)
            f.write("=" * 90 + "\n")
            f.write("SUMMARY\n")
            f.write("=" * 90 + "\n")
            f.write(
                f"  Baseline:  {int(baseline_correct)}/{total} correct "
                f"({baseline_correct / total:.1%})\n"
            )
            f.write(
                f"  Optimized: {int(optimized_correct)}/{total} correct "
                f"({optimized_correct / total:.1%})\n"
            )
            f.write(f"  Delta:     {int(optimized_correct - baseline_correct):+d}\n")
            f.write("=" * 90 + "\n")

        mlflow.log_artifacts(str(comparison_dir), artifact_path="prompt_comparison")

        print(f"💾 Saved to: {comparison_dir}/")
        print()
        print(f"   {test_question_path}")
        print("     └─ Shared benchmark question (prompt extraction sample)")
        print()
        print(f"   {baseline_instr_path}")
        print(f"   {optimized_instr_path}")
        print("     └─ System instructions (diff these to see rewritten prompt)")
        print()
        print(f"   {baseline_demos_path}")
        print(f"   {optimized_demos_path}")
        print("     └─ Few-shot demos (diff these to see added examples)")
        print()
        print(f"   {results_path}")
        print("     └─ Answer comparison for every dev set question")
        print()
        print("🔍 Compare instructions:")
        print(f"   diff {baseline_instr_path} {optimized_instr_path}")
        print()
        print("🔍 Compare demos:")
        print(f"   diff {baseline_demos_path} {optimized_demos_path}")
        print()
        print("🔍 View results:")
        print(f"   cat {results_path}")

    print("\n" + "=" * 70)
    print("📊 View results in MLflow UI: http://localhost:5001")
    print("=" * 70)
    print("""
What MLflow Tracked:
--------------------
1. Optimizer Parameters
   - Number of few-shot examples
   - Number of candidates explored
   - Configuration settings

2. Program States
   - Initial instructions and demos
   - Optimized instructions and demos
   - Intermediate states

3. Datasets
   - Training examples
   - Evaluation examples

4. Performance Progression
   - Metric changes over time
   - Performance at each evaluation step

5. Execution Traces
   - Model responses
   - Intermediate prompts
   - Full execution flow
""")


# =============================================================================
# STEP 6: Alternative - Custom Callback for Real-time Monitoring
# =============================================================================
class OptimizationMonitor:
    """
    Custom monitor for real-time optimization progress tracking.
    Use this if you need custom logging beyond MLflow.
    """

    def __init__(self):
        self.iteration = 0
        self.best_score = 0.0
        self.history = []

    def on_iteration(self, score: float, program_state: dict):
        """Called after each optimization iteration."""
        self.iteration += 1
        self.history.append(
            {
                "iteration": self.iteration,
                "score": score,
                "timestamp": __import__("datetime").datetime.now().isoformat(),
            }
        )

        if score > self.best_score:
            self.best_score = score
            print(f"🎯 New best score: {score:.4f} at iteration {self.iteration}")
        else:
            print(f"   Iteration {self.iteration}: score = {score:.4f}")

    def summary(self):
        """Print optimization summary."""
        print("\n📊 Optimization Summary:")
        print(f"   Total iterations: {self.iteration}")
        print(f"   Best score: {self.best_score:.4f}")
        print(f"   Score progression: {[h['score'] for h in self.history]}")


# =============================================================================
# Main Entry Point
# =============================================================================
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════╗
║          DSPy Optimization Monitoring Example                    ║
╠══════════════════════════════════════════════════════════════════╣
║  Prerequisites:                                                  ║
║  1. Install: uv sync                                             ║
║  2. Set API key: export ANTHROPIC_API_KEY=your-key               ║
║  3. Start MLflow: mlflow server --host 0.0.0.0 --port 5001       ║
║  4. Run: uv run -m src.dspy_optimization_monitoring              ║
╠══════════════════════════════════════════════════════════════════╣
║  Available Datasets:                                             ║
║  - multihop: Multi-hop reasoning (default)                       ║
║  - math: Math word problems                                      ║
║  - sentiment: Contextual sentiment analysis                      ║
║  - reading: Reading comprehension                                ║
╚══════════════════════════════════════════════════════════════════╝
    """)

    # You can change the dataset type here
    # Options: "multihop", "math", "sentiment", "reading"
    dataset_type: Literal["multihop", "math", "sentiment", "reading"] = "multihop"

    print(f"\n🎯 Running optimization with '{dataset_type}' dataset\n")
    run_optimization_with_monitoring(dataset_type=dataset_type)
