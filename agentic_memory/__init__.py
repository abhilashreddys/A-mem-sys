"""
Agentic Memory - A memory system for LLM agents

This package provides:
- AgenticMemorySystem: Core memory management with evolution capabilities
- MemAgentQA: Inference wrapper for trajectory question answering
- LLMController: Multi-backend LLM support
- ChromaRetriever: Vector database retrieval
"""

from .memory_system import AgenticMemorySystem, MemoryNote
from .llm_controller import LLMController
from .retrievers import ChromaRetriever
from .memagent_qa import MemAgentQA, create_memagent_qa, trajectory_to_text

__all__ = [
    "AgenticMemorySystem",
    "MemoryNote",
    "LLMController",
    "ChromaRetriever",
    "MemAgentQA",
    "create_memagent_qa",
    "trajectory_to_text",
]

__version__ = "0.0.1"
