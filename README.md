# DSPy Prompt Optimization Monitoring

A demonstration project showcasing **DSPy's prompt optimization capabilities** with **MLflow tracking**. This project demonstrates how DSPy can automatically improve prompts and few-shot examples by leveraging language models themselves.

## 🎯 Purpose

This project demonstrates DSPy's ability to optimize prompts through challenging tasks where:
- Baseline performance is **40-70%** (not trivial 100% accuracy)
- Optimization shows **measurable improvement** (typically +15-30% accuracy)
- The difference between input and optimized prompts is **clearly observable**

## 🚀 Key Features

- **Challenging Datasets**: Four different task types that require reasoning
- **MLflow Integration**: Automatic tracking of optimization process
- **Before/After Comparison**: Clear metrics showing improvement
- **Flexible Architecture**: Modular dataset and program design

## 📊 Available Datasets

### 1. Multi-Hop Reasoning (Default)
Requires chaining multiple facts together.

**Example:**
```
Context: "Alice is taller than Bob. Bob is taller than Charlie."
Question: "Who is the tallest?"
Answer: "Alice"
```

- Training examples: 14
- Dev examples: 7
- Expected baseline: ~45-55%
- Expected optimized: ~75-90%

### 2. Math Word Problems
Multi-step arithmetic reasoning problems.

**Example:**
```
Question: "A store sells apples for $3 per bag. If you buy 4 bags, 
you get a $2 discount. How much do 4 bags cost?"
Answer: "10"
```

- Training examples: 14
- Dev examples: 6
- Expected baseline: ~35-50%
- Expected optimized: ~65-85%

### 3. Contextual Sentiment Analysis
Sentiment analysis with nuance, sarcasm, and mixed emotions.

**Example:**
```
Text: "The food was amazing but the service was terrible."
Answer: "Mixed"
```

- Training examples: 14
- Dev examples: 6
- Expected baseline: ~50-60%
- Expected optimized: ~75-90%

### 4. Reading Comprehension
Inference from context (implicit information).

**Example:**
```
Passage: "Maria rushed through the door, drops of water dripping 
from her coat. She grabbed a towel and started drying her hair."
Question: "What was the weather like outside?"
Answer: "Rainy"
```

- Training examples: 10
- Dev examples: 5
- Expected baseline: ~40-55%
- Expected optimized: ~70-85%

## 🛠️ Setup

### Prerequisites

1. **Python 3.12+** (managed by `uv`)
2. **Anthropic API Key** (or other LLM provider)
3. **MLflow Server** running on port 5001

### Installation

```bash
# Clone or navigate to the project
cd poc-dspy-26_01_13

# Install dependencies with uv
uv sync

# Set your API key
export ANTHROPIC_API_KEY="your-api-key-here"

# Start MLflow server (in a separate terminal)
mlflow server --host 0.0.0.0 --port 5001
```

## 🎮 Usage

### Basic Usage

```bash
# Run with default dataset (multihop reasoning)
uv run -m src.dspy_optimization_monitoring
```

### Change Dataset

Edit `src/dspy_optimization_monitoring.py` line 398:

```python
# Options: "multihop", "math", "sentiment", "reading"
dataset_type: Literal["multihop", "math", "sentiment", "reading"] = "multihop"
```

Or modify the code to accept command-line arguments.

### Test Datasets Only

```bash
# View all dataset samples
uv run -m src.datasets
```

## 📈 What Gets Tracked in MLflow

When you run the optimization, MLflow automatically tracks:

### 1. **Optimizer Parameters**
- Dataset type and size
- Number of few-shot examples
- Number of optimization candidates
- Configuration settings

### 2. **Program States**
- Initial instructions and demonstrations
- Optimized instructions and demonstrations  
- Intermediate states during optimization

### 3. **Datasets**
- Training examples used
- Evaluation examples tested

### 4. **Performance Metrics**
- **Baseline accuracy**: Performance before optimization
- **Final accuracy**: Performance after optimization
- **Improvement**: Absolute improvement (e.g., +0.23 = +23%)
- **Improvement percent**: Relative improvement percentage

### 5. **Execution Traces**
- Model responses at each step
- Intermediate prompts generated
- Full execution flow

### 6. **Artifacts**
- Saved optimized program (JSON format)

## 📊 Viewing Results

1. **Start MLflow UI** (if not already running):
   ```bash
   mlflow server --host 0.0.0.0 --port 5001
   ```

2. **Open browser**: http://localhost:5001

3. **Navigate to**: "DSPy-Prompt-Optimization-Demo" experiment

4. **Compare runs**: View metrics, parameters, and artifacts

## 🎯 Expected Results

### Typical Output

```
✅ Optimization Complete!
======================================================================
   Baseline accuracy:  42.86%
   Optimized accuracy: 71.43%
   Improvement:        +28.57% (+66.7%)
======================================================================
```

### What This Shows

- **Baseline**: Simple ChainOfThought without optimization
- **Optimized**: After BootstrapFewShot finds better examples and instructions
- **Improvement**: Clear, measurable enhancement in accuracy

## 🏗️ Project Structure

```
poc-dspy-26_01_13/
├── src/
│   ├── dspy_optimization_monitoring.py  # Main script
│   └── datasets.py                      # Challenging datasets
├── pyproject.toml                       # Dependencies
├── uv.lock                              # Lock file
└── README.md                            # This file
```

## 🔧 Customization

### Add Your Own Dataset

1. **Add to `src/datasets.py`**:
   ```python
   def get_custom_dataset() -> tuple[list[dspy.Example], list[dspy.Example]]:
       data = [
           {"input": "...", "output": "..."},
           # ... more examples
       ]
       examples = [dspy.Example(**d).with_inputs("input") for d in data]
       return examples[:train_size], examples[train_size:]
   ```

2. **Create corresponding program**:
   ```python
   class CustomProgram(dspy.Module):
       def __init__(self):
           super().__init__()
           self.generate = dspy.ChainOfThought("input -> output")
       
       def forward(self, input: str):
           return self.generate(input=input)
   ```

3. **Update the selection logic** in `get_program_for_dataset()`

### Change Optimizer

The project uses `BootstrapFewShot` by default. To use `MIPROv2`:

```python
from dspy.teleprompt import MIPROv2

optimizer = MIPROv2(
    metric=flexible_metric,
    auto="light",  # Options: light, medium, heavy
)

optimized_program = optimizer.compile(
    program.deepcopy(),
    trainset=trainset,
    max_bootstrapped_demos=3,
    max_labeled_demos=3,
)
```

### Adjust Metric Strictness

Edit `flexible_metric()` in `dspy_optimization_monitoring.py`:

```python
# For stricter matching
if len(expected_words) <= 3:
    # Require exact match
    if expected_clean == predicted_clean:
        return 1.0
    return 0.0

# For more lenient matching
overlap_ratio = overlap / len(expected_words)
if overlap_ratio >= 0.5:  # Lower threshold
    return 1.0
```

## 🐛 Troubleshooting

### Port 5000 Already in Use

**Error**: `MlflowException: API request failed with error code 403`

**Solution**: Port 5000 is often used by macOS Control Center. Use port 5001 instead (already configured in this project).

### API Key Issues

**Error**: `Could not configure LM`

**Solution**: 
```bash
# Set your API key
export ANTHROPIC_API_KEY="your-key"

# Or use another provider
export OPENAI_API_KEY="your-key"
```

Then update the model in `dspy_optimization_monitoring.py`:
```python
lm = dspy.LM(
    model="openai/gpt-4o-mini",  # or your preferred model
    api_key=environ.get("OPENAI_API_KEY"),
)
```

### MLflow Server Not Running

**Error**: Connection refused to localhost:5001

**Solution**: Start MLflow in a separate terminal:
```bash
mlflow server --host 0.0.0.0 --port 5001
```

## 📚 Learn More

- **DSPy Documentation**: https://dspy-docs.vercel.app/
- **MLflow Documentation**: https://mlflow.org/docs/latest/index.html
- **DSPy GitHub**: https://github.com/stanfordnlp/dspy

## 🎓 Key Takeaways

1. **Challenging tasks are essential** for demonstrating optimization
2. **Baseline matters** - start with 40-70% accuracy, not 100%
3. **MLflow tracks everything** - no manual logging needed
4. **Modular design** - separate datasets from logic
5. **Measurable improvements** - optimization should show clear gains

## 📝 License

This is a demonstration/proof-of-concept project for learning purposes.

## 🤝 Contributing

This is a personal learning project, but feel free to:
- Fork and experiment
- Add more challenging datasets
- Try different optimizers
- Share your results!

---

**Happy Optimizing! 🚀**