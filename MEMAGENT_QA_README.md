# MemAgentQA: A-mem Inference Wrapper for Trajectory Question Answering

A unified inference interface that wraps A-mem's capabilities for evaluating memory-based question answering on agent trajectories. This wrapper preserves A-mem's core strengths (multi-backend LLM support, semantic analysis) while providing a standardized interface for evaluation pipelines.

## 🎯 Purpose

This wrapper enables you to:
- **Build memories from agent trajectories** using A-mem's LLM infrastructure
- **Answer questions** about agent behavior using constructed memories
- **Evaluate baselines consistently** using a unified interface
- **Leverage multiple LLM backends** (OpenAI, Ollama, SGLang, OpenRouter)

## 🏗️ Architecture

### Integration with A-mem

```
┌─────────────────────────────────────────────────────────┐
│                    MemAgentQA                           │
│  (Unified Evaluation Interface)                         │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌─────────────────┐        ┌──────────────────────┐  │
│  │ build_memory    │        │ answer_question      │  │
│  │ (global)        │        │                      │  │
│  └────────┬────────┘        └──────────┬───────────┘  │
│           │                            │              │
│  ┌────────▼─────────────────────────┐  │              │
│  │  build_memory_w_question         │  │              │
│  │  (question-aware)                │  │              │
│  └────────┬─────────────────────────┘  │              │
│           │                            │              │
│           ▼                            ▼              │
│  ┌────────────────────────────────────────────────┐   │
│  │      A-mem LLMController                       │   │
│  │  (Multi-backend: OpenAI/Ollama/SGLang/OR)      │   │
│  └────────────────────────────────────────────────┘   │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### What A-mem Provides

✅ **LLMController**: Multi-backend LLM support with unified interface
✅ **Structured responses**: JSON schema validation and parsing
✅ **Multiple backends**: OpenAI, Ollama, SGLang, OpenRouter
✅ **Error handling**: Graceful fallbacks and error recovery

### What MemAgentQA Adds

✅ **Recurrent memory processing**: Chunked trajectory processing with iterative memory updates
✅ **Per-question memory management**: Isolated memory contexts for each question
✅ **Trajectory format handling**: Conversion from JSON to text format
✅ **Unified evaluation interface**: Standardized methods for memory building and QA

## 📋 Class Specification

### Initialization

```python
from agentic_memory import MemAgentQA
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

qa = MemAgentQA(
    num_questions=10,              # Total questions for this trajectory
    model="gpt-4o-mini",           # Model name
    tokenizer=tokenizer,           # Tokenizer for chunking
    llm_backend="openai",          # Backend: "openai", "ollama", "sglang", "openrouter"
    api_key="your-api-key",        # API key (optional if set in env)
    temperature=0.7,               # Temperature for memory building
    max_context_len=120000,        # Max context length for recurrent processing
    chunk_size=5000                # Chunk size for recurrent processing
)
```

### Core Methods

#### 1. `build_memory(task_description, trajectory)` - Global Memory

Builds a **single global memory** from the trajectory and replicates it to all question slots.

```python
memory = qa.build_memory(
    task_description="Navigate to the kitchen and find a coffee mug",
    trajectory=trajectory_data["trajectory"]
)

# Result: self.memory_list[i] is identical for all i
```

**Use case**: When all questions share the same context.

#### 2. `build_memory_w_question(task_description, trajectory, questions)` - Question-Aware Memory

Builds **unique memories** for each question by processing the trajectory with question-specific context.

```python
memories = qa.build_memory_w_question(
    task_description="Navigate to the kitchen and find a coffee mug",
    trajectory=trajectory_data["trajectory"],
    questions=[
        "Where did the agent find the mug?",
        "What items were on the countertop?",
        "How many turns did it take?"
    ]
)

# Result: self.memory_list[i] contains unique memory for questions[i]
```

**Use case**: When questions require different contextual focus.

#### 3. `answer_question(questions)` - Question Answering

Generates answers using the previously constructed memories.

```python
answers = qa.answer_question([
    "Where did the agent find the mug?",
    "What items were on the countertop?",
    "How many turns did it take?"
])

# Returns: List of answer strings
```

## 📊 Trajectory Data Format

Your trajectory data should follow this format:

```python
trajectory = {
    "episode_id": "episode_001",
    "task": "Navigate to the kitchen and find a coffee mug",
    "game_file": "kitchen_env.json",
    "source": "alfworld",
    "state": "success",
    "num_turns": 5,
    "total_tokens": 1250,
    "trajectory": [
        {
            "turn_idx": 0,
            "action": "go to kitchen",
            "observation": "You are now in the kitchen...",
            "action_space": ["go to kitchen", "examine countertop"]
        },
        {
            "turn_idx": 1,
            "action": "examine countertop",
            "observation": "On the countertop, you see...",
            "action_space": ["examine toaster", "open cabinet"]
        },
        # ... more turns
    ]
}
```

## 🚀 Quick Start Example

```python
from agentic_memory import MemAgentQA, create_memagent_qa
from transformers import AutoTokenizer
import os

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Create instance
qa = create_memagent_qa(
    num_questions=5,
    model="gpt-4o-mini",
    tokenizer=tokenizer,
    llm_backend="openai",
    api_key=os.getenv("OPENAI_API_KEY")
)

# Build global memory
qa.build_memory(
    task_description=trajectory_data["task"],
    trajectory=trajectory_data["trajectory"]
)

# Answer questions
questions = [
    "What was the agent's goal?",
    "Where did the agent find the item?",
    "How many steps were taken?",
    "What was the final action?",
    "Was the task successful?"
]

answers = qa.answer_question(questions)

# Print results
for q, a in zip(questions, answers):
    print(f"Q: {q}")
    print(f"A: {a}\n")
```

## 🔧 LLM Backend Configuration

### OpenAI

```python
qa = MemAgentQA(
    num_questions=10,
    model="gpt-4o-mini",
    tokenizer=tokenizer,
    llm_backend="openai",
    api_key=os.getenv("OPENAI_API_KEY")
)
```

### OpenRouter (Multi-provider)

```python
qa = MemAgentQA(
    num_questions=10,
    model="openai/gpt-4o-mini",  # or "anthropic/claude-3.5-sonnet"
    tokenizer=tokenizer,
    llm_backend="openrouter",
    api_key=os.getenv("OPENROUTER_API_KEY")
)
```

### SGLang (Fast Local Inference)

```python
# First, start SGLang server:
# python -m sglang.launch_server \
#     --model-path meta-llama/Llama-3.1-8B-Instruct \
#     --host 0.0.0.0 \
#     --port 30000

qa = MemAgentQA(
    num_questions=10,
    model="meta-llama/Llama-3.1-8B-Instruct",
    tokenizer=tokenizer,
    llm_backend="sglang",
    sglang_host="http://localhost",
    sglang_port=30000
)
```

### Ollama (Local)

```python
qa = MemAgentQA(
    num_questions=10,
    model="llama2",
    tokenizer=tokenizer,
    llm_backend="ollama"
)
```

## ⚡ Async Support

For better performance with I/O-bound operations:

```python
import asyncio

async def process_trajectory():
    # Build memory asynchronously
    memory = await qa.build_memory_async(task_description, trajectory)

    # Answer questions asynchronously
    answers = await qa.answer_question_async(questions)

    return answers

# Run async
answers = asyncio.run(process_trajectory())
```

## 🔍 How It Works

### Recurrent Memory Processing

```
Trajectory Text (120K tokens)
       ↓
   Tokenize
       ↓
   Split into chunks (5K tokens each)
       ↓
   ┌─────────────────────────┐
   │ For each chunk:         │
   │  1. Read chunk          │
   │  2. Update memory       │
   │  3. Repeat              │
   └─────────────────────────┘
       ↓
   Final Memory String
       ↓
   Replicate to all questions (global)
   OR
   Store per question (question-aware)
```

### Memory Templates

**Memory Update Template**:
```
You are presented with a section of agent trajectory. Update the memory
with new information while retaining relevant details from previous memory.

<memory>
{previous_memory}
</memory>

<trajectory_section>
{current_chunk}
</trajectory_section>

Updated memory:
```

**Question Answering Template**:
```
You are presented with accumulated memory of an agent's trajectory.
Answer the following question based on the memory.

<memory>
{memory}
</memory>

<question>
{question}
</question>

Answer:
```

## 📈 Performance Considerations

### Memory Building
- **Chunk size**: Adjust `chunk_size` based on your model's context window
- **Max context**: Set `max_context_len` to avoid exceeding model limits
- **Temperature**: Use 0.7 for memory building (balance creativity/consistency)

### Question Answering
- **Temperature**: Use 0.0 for QA (maximize consistency)
- **Max tokens**: Default 512 for answers (adjust as needed)

### Async Processing
- Use async methods for better throughput when processing multiple trajectories
- A-mem's LLMController handles connection pooling automatically

## 🧪 Testing

Run the example script to test your setup:

```bash
# Set your API key
export OPENAI_API_KEY="your-key-here"

# Run examples
python examples/memagent_qa_example.py
```

## 🔗 Integration Points

### With A-mem Core

```python
# Access A-mem's LLM controller directly
llm_controller = qa.llm_controller

# Use for custom completions
response = llm_controller.get_completion(
    prompt="Your custom prompt",
    response_format=None,
    temperature=0.7
)
```

### With Evaluation Pipelines

```python
# Standard evaluation loop
for trajectory_file in trajectory_files:
    # Load trajectory
    trajectory = load_json(trajectory_file)

    # Initialize QA
    qa = create_memagent_qa(
        num_questions=len(questions),
        model=model_name,
        tokenizer=tokenizer,
        llm_backend=backend
    )

    # Build memory (choose approach)
    if use_global_memory:
        qa.build_memory(trajectory["task"], trajectory["trajectory"])
    else:
        qa.build_memory_w_question(
            trajectory["task"],
            trajectory["trajectory"],
            questions
        )

    # Answer and evaluate
    answers = qa.answer_question(questions)
    scores = evaluate(answers, ground_truth)
```

## 📝 Notes

### What's Preserved from A-mem

✅ Multi-backend LLM support (OpenAI, Ollama, SGLang, OpenRouter)
✅ Structured response handling
✅ Error recovery and graceful fallbacks
✅ Efficient LLM interaction patterns

### What's Customized for Evaluation

✅ Recurrent trajectory processing
✅ Per-question memory isolation
✅ Standardized interface (build_memory, build_memory_w_question, answer_question)
✅ Trajectory format conversion

### Limitations

⚠️ Currently uses simple recurrent processing (not A-mem's full memory evolution)
⚠️ Question-aware memory doesn't use ChromaDB retrieval yet (can be extended)
⚠️ Synchronous LLM calls in default mode (use async methods for better performance)

## 🛠️ Future Enhancements

Potential extensions:
- [ ] ChromaDB integration for question-aware retrieval
- [ ] A-mem memory evolution for trajectory analysis
- [ ] Batch processing support
- [ ] Memory caching for repeated evaluations
- [ ] Enhanced question-aware memory with semantic retrieval

## 📚 Citation

If you use this code in your research, please cite A-mem:

```bibtex
@article{xu2025mem,
  title={A-mem: Agentic memory for llm agents},
  author={Xu, Wujiang and Liang, Zujie and Mei, Kai and Gao, Hang and Tan, Juntao and Zhang, Yongfeng},
  journal={arXiv preprint arXiv:2502.12110},
  year={2025}
}
```

## 📄 License

This project is licensed under the MIT License. See LICENSE for details.

---

For questions or issues, please open an issue on the GitHub repository.
