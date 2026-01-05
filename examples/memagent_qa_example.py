"""
Example usage of MemAgentQA wrapper for A-mem

This script demonstrates how to use the MemAgentQA class to:
1. Build global memory from agent trajectories
2. Build question-aware memory
3. Answer questions using the constructed memories

Usage:
    python examples/memagent_qa_example.py
"""

import os
import sys
from transformers import AutoTokenizer

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agentic_memory.memagent_qa import MemAgentQA, create_memagent_qa


# Sample trajectory data (matching the specified format)
sample_trajectory = {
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
            "observation": "You are now in the kitchen. You see a countertop, a sink, and a cabinet.",
            "action_space": ["go to kitchen", "go to living room", "examine countertop"]
        },
        {
            "turn_idx": 1,
            "action": "examine countertop",
            "observation": "On the countertop, you see a toaster, a plate, and a coffee maker.",
            "action_space": ["examine toaster", "examine plate", "open cabinet"]
        },
        {
            "turn_idx": 2,
            "action": "open cabinet",
            "observation": "You open the cabinet. Inside, you see several mugs and glasses.",
            "action_space": ["take mug", "take glass", "close cabinet"]
        },
        {
            "turn_idx": 3,
            "action": "take mug",
            "observation": "You take a coffee mug from the cabinet.",
            "action_space": ["examine mug", "put mug on countertop", "go to living room"]
        },
        {
            "turn_idx": 4,
            "action": "examine mug",
            "observation": "It's a white ceramic coffee mug in good condition. Task completed!",
            "action_space": []
        }
    ]
}

# Sample questions about the trajectory
sample_questions = [
    "Where did the agent find the coffee mug?",
    "What items were on the countertop?",
    "How many turns did it take to complete the task?",
    "What was the final action taken?",
    "Was the task successful?"
]


def example_global_memory():
    """
    Example 1: Build global memory (same for all questions)
    """
    print("=" * 80)
    print("Example 1: Global Memory Building")
    print("=" * 80)

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Create MemAgentQA instance
    qa = create_memagent_qa(
        num_questions=len(sample_questions),
        model="gpt-4o-mini",  # Change to your model
        tokenizer=tokenizer,
        llm_backend="openai",  # Options: "openai", "ollama", "sglang", "openrouter"
        api_key=os.getenv("OPENAI_API_KEY"),  # Set your API key
        temperature=0.7
    )

    # Build global memory
    print(f"\nBuilding memory from {len(sample_trajectory['trajectory'])} trajectory steps...")
    memory = qa.build_memory(
        task_description=sample_trajectory["task"],
        trajectory=sample_trajectory["trajectory"]
    )

    print(f"\nBuilt Global Memory:")
    print("-" * 80)
    print(memory)
    print("-" * 80)

    # Answer questions
    print(f"\nAnswering {len(sample_questions)} questions...")
    answers = qa.answer_question(sample_questions)

    print("\nQuestions and Answers:")
    print("=" * 80)
    for i, (question, answer) in enumerate(zip(sample_questions, answers), 1):
        print(f"\nQ{i}: {question}")
        print(f"A{i}: {answer}")
    print("=" * 80)


def example_question_aware_memory():
    """
    Example 2: Build question-aware memory (unique for each question)
    """
    print("\n\n")
    print("=" * 80)
    print("Example 2: Question-Aware Memory Building")
    print("=" * 80)

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Create MemAgentQA instance
    qa = create_memagent_qa(
        num_questions=len(sample_questions),
        model="gpt-4o-mini",
        tokenizer=tokenizer,
        llm_backend="openai",
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.7
    )

    # Build question-aware memory
    print(f"\nBuilding question-aware memory for {len(sample_questions)} questions...")
    memories = qa.build_memory_w_question(
        task_description=sample_trajectory["task"],
        trajectory=sample_trajectory["trajectory"],
        questions=sample_questions
    )

    print(f"\nBuilt {len(memories)} question-specific memories")

    # Answer questions
    print(f"\nAnswering questions using question-aware memories...")
    answers = qa.answer_question(sample_questions)

    print("\nQuestions and Answers:")
    print("=" * 80)
    for i, (question, answer) in enumerate(zip(sample_questions, answers), 1):
        print(f"\nQ{i}: {question}")
        print(f"A{i}: {answer}")
    print("=" * 80)


def example_different_backends():
    """
    Example 3: Using different LLM backends
    """
    print("\n\n")
    print("=" * 80)
    print("Example 3: Different LLM Backends")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Example with OpenRouter
    print("\n--- Using OpenRouter Backend ---")
    qa_openrouter = MemAgentQA(
        num_questions=2,
        model="openai/gpt-4o-mini",  # OpenRouter model format
        tokenizer=tokenizer,
        llm_backend="openrouter",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )

    # Example with SGLang (local)
    print("\n--- Using SGLang Backend (Local) ---")
    qa_sglang = MemAgentQA(
        num_questions=2,
        model="meta-llama/Llama-3.1-8B-Instruct",
        tokenizer=tokenizer,
        llm_backend="sglang",
        sglang_host="http://localhost",
        sglang_port=30000
    )

    # Example with Ollama (local)
    print("\n--- Using Ollama Backend (Local) ---")
    qa_ollama = MemAgentQA(
        num_questions=2,
        model="llama2",
        tokenizer=tokenizer,
        llm_backend="ollama"
    )

    print("\nBackends initialized successfully!")
    print("Choose the backend based on your setup and requirements.")


async def example_async_processing():
    """
    Example 4: Async processing for better performance
    """
    print("\n\n")
    print("=" * 80)
    print("Example 4: Async Processing")
    print("=" * 80)

    import asyncio

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    qa = create_memagent_qa(
        num_questions=len(sample_questions),
        model="gpt-4o-mini",
        tokenizer=tokenizer,
        llm_backend="openai",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    # Build memory asynchronously
    print("\nBuilding memory asynchronously...")
    memory = await qa.build_memory_async(
        task_description=sample_trajectory["task"],
        trajectory=sample_trajectory["trajectory"]
    )

    print("\nMemory built!")

    # Answer questions asynchronously
    print("\nAnswering questions asynchronously...")
    answers = await qa.answer_question_async(sample_questions)

    print("\nQuestions and Answers:")
    print("=" * 80)
    for i, (question, answer) in enumerate(zip(sample_questions, answers), 1):
        print(f"\nQ{i}: {question}")
        print(f"A{i}: {answer}")


def main():
    """
    Run all examples
    """
    print("\n" + "=" * 80)
    print("MemAgentQA Examples - A-mem Inference Wrapper")
    print("=" * 80)

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\nWARNING: OPENAI_API_KEY not set in environment variables.")
        print("Please set your API key to run these examples:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        print("\nAlternatively, modify the examples to use a different backend (ollama, sglang, etc.)")
        return

    # Run examples
    try:
        # Example 1: Global memory
        example_global_memory()

        # Example 2: Question-aware memory
        # example_question_aware_memory()

        # Example 3: Different backends
        # example_different_backends()

        # Example 4: Async processing
        # import asyncio
        # asyncio.run(example_async_processing())

    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("Examples completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
