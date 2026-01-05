"""
MemAgentQA: A-mem Inference Wrapper for Trajectory Question Answering

This module provides a unified interface for building memories from agent trajectories
and answering questions about them. It integrates A-mem's LLM backend infrastructure
with custom recurrent memory processing logic.

Key Features:
- Global memory building (same context for all questions)
- Question-aware memory building (unique context per question)
- Multi-backend LLM support (OpenAI, Ollama, SGLang, OpenRouter)
- Recurrent memory processing with chunking
- Trajectory format conversion and handling

Usage:
    from agentic_memory.memagent_qa import MemAgentQA

    # Initialize with your configuration
    qa = MemAgentQA(
        num_questions=10,
        model="gpt-4o-mini",
        tokenizer=tokenizer,
        llm_backend="openai"
    )

    # Build global memory
    qa.build_memory(task_description, trajectory)

    # Or build question-aware memory
    qa.build_memory_w_question(task_description, trajectory, questions)

    # Answer questions
    answers = qa.answer_question(questions)
"""

import asyncio
import aiohttp
from typing import List, Dict, Any, Optional
from .llm_controller import LLMController
import logging

logger = logging.getLogger(__name__)

# Configuration constants
RECURRENT_MAX_CONTEXT_LEN = 120000
RECURRENT_CHUNK_SIZE = 5000
RECURRENT_MAX_NEW = 1024
ANSWER_MAX_TOKENS = 512

# Prompt templates
TEMPLATE_MEMORY_UPDATE = """You are presented with a section of agent trajectory (actions and observations). Please read the provided section carefully and update the memory with the new information that summarizes the agent's progress. Be sure to retain all relevant details from the previous memory while adding any new, useful information.

<memory>
{memory}
</memory>

<trajectory_section>
{chunk}
</trajectory_section>

Updated memory:
"""

TEMPLATE_QA = """You are presented with accumulated memory of an agent's trajectory. Please answer the following question based on the memory.

<memory>
{memory}
</memory>

<question>
{question}
</question>

Please provide a concise and accurate answer based on the memory above. Only provide the answer without additional explanation.

Answer:
"""

NO_MEMORY = "No previous memory"


def trajectory_to_text(trajectory: List[Dict[str, Any]], task_description: str = "") -> str:
    """
    Convert trajectory list to text format.

    Args:
        trajectory: List of trajectory steps with turn_idx, action, observation
        task_description: Optional task description to prepend

    Returns:
        Formatted text representation of the trajectory
    """
    text_parts = []

    # Add task description if provided
    if task_description:
        text_parts.append(f"Task: {task_description}\n")

    # Convert each trajectory step to text
    for step in trajectory:
        turn_idx = step.get('turn_idx', 'N/A')
        action = step.get('action', 'N/A')
        observation = step.get('observation', 'N/A')

        text_parts.append(f"Turn {turn_idx}:")
        text_parts.append(f"  Action: {action}")
        text_parts.append(f"  Observation: {observation}")

    return "\n".join(text_parts)


class MemAgentQA:
    """
    MemAgent QA handler using A-mem's infrastructure with recurrent memory processing.

    This class wraps A-mem's LLMController to provide a unified interface for:
    1. Building global memories from trajectories
    2. Building question-aware memories
    3. Answering questions using constructed memories

    Attributes:
        num_questions: Total number of questions for this trajectory
        memory_list: List of size num_questions storing memory contexts
        llm_controller: A-mem's LLM controller for backend interactions
        tokenizer: Tokenizer for chunking trajectory text
    """

    def __init__(
        self,
        num_questions: int,
        model: str,
        tokenizer,
        llm_backend: str = "openai",
        api_key: Optional[str] = None,
        url: Optional[str] = None,
        sglang_host: str = "http://localhost",
        sglang_port: int = 30000,
        max_context_len: int = RECURRENT_MAX_CONTEXT_LEN,
        chunk_size: int = RECURRENT_CHUNK_SIZE,
        temperature: float = 0.7
    ):
        """
        Initialize MemAgent QA with A-mem's LLM infrastructure.

        Args:
            num_questions: Number of questions for this trajectory
            model: Model name (e.g., "gpt-4o-mini", "llama2")
            tokenizer: Tokenizer for encoding trajectory text
            llm_backend: Backend to use ("openai", "ollama", "sglang", "openrouter")
            api_key: API key for the LLM service
            url: Custom API endpoint URL (optional)
            sglang_host: SGLang server host (default: "http://localhost")
            sglang_port: SGLang server port (default: 30000)
            max_context_len: Maximum context length for recurrent processing
            chunk_size: Size of chunks for recurrent processing
            temperature: Temperature for LLM generation
        """
        self.num_questions = num_questions
        self.model = model
        self.tokenizer = tokenizer
        self.memory_list = [None] * num_questions
        self.max_context_len = max_context_len
        self.chunk_size = chunk_size
        self.temperature = temperature

        # Initialize A-mem's LLM controller
        self.llm_controller = LLMController(
            backend=llm_backend,
            model=model,
            api_key=api_key,
            sglang_host=sglang_host,
            sglang_port=sglang_port
        )

        logger.info(f"Initialized MemAgentQA with {llm_backend} backend, model: {model}")

    def _process_trajectory_recurrently(
        self,
        trajectory_text: str,
        template: str = TEMPLATE_MEMORY_UPDATE
    ) -> str:
        """
        Process trajectory text recurrently through chunks.

        This implements the core recurrent memory building logic:
        1. Tokenize the trajectory text
        2. Split into chunks
        3. Iteratively update memory by processing each chunk

        Args:
            trajectory_text: Full trajectory as text
            template: Prompt template for memory update

        Returns:
            Final accumulated memory string
        """
        # Tokenize the trajectory
        input_ids = self.tokenizer.encode(trajectory_text)

        # Truncate if too long (keep start and end)
        if len(input_ids) > self.max_context_len:
            half_len = self.max_context_len // 2
            input_ids = input_ids[:half_len] + input_ids[-half_len:]

        memory = NO_MEMORY

        # Process trajectory in chunks
        for i in range(0, len(input_ids), self.chunk_size):
            chunk_ids = input_ids[i:i + self.chunk_size]
            chunk_text = self.tokenizer.decode(chunk_ids)

            # Build prompt for this chunk
            prompt = template.format(
                chunk=chunk_text,
                memory=memory
            )

            try:
                # Use A-mem's LLM controller for completion
                response = self.llm_controller.get_completion(
                    prompt,
                    response_format=None,  # Free-form text response
                    temperature=self.temperature
                )
                memory = response.strip()

            except Exception as e:
                logger.error(f"Error processing chunk {i}: {e}")
                # Continue with current memory if chunk fails
                continue

        return memory

    async def _process_trajectory_recurrently_async(
        self,
        trajectory_text: str,
        template: str = TEMPLATE_MEMORY_UPDATE
    ) -> str:
        """
        Async version of recurrent trajectory processing.

        Args:
            trajectory_text: Full trajectory as text
            template: Prompt template for memory update

        Returns:
            Final accumulated memory string
        """
        # Tokenize the trajectory
        input_ids = self.tokenizer.encode(trajectory_text)

        # Truncate if too long (keep start and end)
        if len(input_ids) > self.max_context_len:
            half_len = self.max_context_len // 2
            input_ids = input_ids[:half_len] + input_ids[-half_len:]

        memory = NO_MEMORY

        # Process trajectory in chunks
        for i in range(0, len(input_ids), self.chunk_size):
            chunk_ids = input_ids[i:i + self.chunk_size]
            chunk_text = self.tokenizer.decode(chunk_ids)

            # Build prompt for this chunk
            prompt = template.format(
                chunk=chunk_text,
                memory=memory
            )

            try:
                # Use A-mem's LLM controller for completion
                response = self.llm_controller.get_completion(
                    prompt,
                    response_format=None,
                    temperature=self.temperature
                )
                memory = response.strip()

            except KeyboardInterrupt as e:
                raise e
            except Exception as e:
                logger.error(f"Error processing chunk {i}: {e}")
                continue

        return memory

    def build_memory(
        self,
        task_description: str,
        trajectory: List[Dict[str, Any]]
    ) -> str:
        """
        Build global memory from trajectory once and copy to all questions.

        This method:
        1. Converts trajectory to text format
        2. Processes it recurrently through chunks
        3. Replicates the final memory to all memory_list slots

        Args:
            task_description: Description of the task
            trajectory: List of trajectory steps

        Returns:
            Accumulated memory string
        """
        logger.info(f"Building global memory for {len(trajectory)} trajectory steps")

        # Convert trajectory to text
        trajectory_text = trajectory_to_text(trajectory, task_description)

        # Process recurrently to build memory
        memory = self._process_trajectory_recurrently(trajectory_text)

        # Replicate to all question slots
        self.memory_list = [memory] * self.num_questions

        logger.info(f"Global memory built and replicated to {self.num_questions} slots")
        return memory

    async def build_memory_async(
        self,
        task_description: str,
        trajectory: List[Dict[str, Any]]
    ) -> str:
        """
        Async version of build_memory.

        Args:
            task_description: Description of the task
            trajectory: List of trajectory steps

        Returns:
            Accumulated memory string
        """
        logger.info(f"Building global memory (async) for {len(trajectory)} trajectory steps")

        # Convert trajectory to text
        trajectory_text = trajectory_to_text(trajectory, task_description)

        # Process recurrently to build memory
        memory = await self._process_trajectory_recurrently_async(trajectory_text)

        # Replicate to all question slots
        self.memory_list = [memory] * self.num_questions

        logger.info(f"Global memory built and replicated to {self.num_questions} slots")
        return memory

    def build_memory_w_question(
        self,
        task_description: str,
        trajectory: List[Dict[str, Any]],
        questions: List[str]
    ) -> List[str]:
        """
        Build question-aware memory for each question.

        This method processes the trajectory separately for each question,
        potentially incorporating question context into the memory building process.

        Args:
            task_description: Description of the task
            trajectory: List of trajectory steps
            questions: List of questions

        Returns:
            List of memory strings (one per question)
        """
        logger.info(f"Building question-aware memory for {len(questions)} questions")

        memories = []
        trajectory_text = trajectory_to_text(trajectory, task_description)

        for idx, question in enumerate(questions):
            logger.info(f"Processing question {idx + 1}/{len(questions)}")

            # Build memory for this specific question
            # You can modify the template to include question context if needed
            memory = self._process_trajectory_recurrently(trajectory_text)

            # Store in memory list
            self.memory_list[idx] = memory
            memories.append(memory)

        logger.info(f"Question-aware memories built for {len(questions)} questions")
        return memories

    async def build_memory_w_question_async(
        self,
        task_description: str,
        trajectory: List[Dict[str, Any]],
        questions: List[str]
    ) -> List[str]:
        """
        Async version of build_memory_w_question.

        Args:
            task_description: Description of the task
            trajectory: List of trajectory steps
            questions: List of questions

        Returns:
            List of memory strings (one per question)
        """
        logger.info(f"Building question-aware memory (async) for {len(questions)} questions")

        memories = []
        trajectory_text = trajectory_to_text(trajectory, task_description)

        for idx, question in enumerate(questions):
            logger.info(f"Processing question {idx + 1}/{len(questions)}")

            # Build memory for this specific question
            memory = await self._process_trajectory_recurrently_async(trajectory_text)

            # Store in memory list
            self.memory_list[idx] = memory
            memories.append(memory)

        logger.info(f"Question-aware memories built for {len(questions)} questions")
        return memories

    def answer_question(self, questions: List[str]) -> List[str]:
        """
        Answer multiple questions based on previously built memories.

        Args:
            questions: List of questions to answer

        Returns:
            List of answer strings
        """
        logger.info(f"Answering {len(questions)} questions")

        answers = []

        for idx, question in enumerate(questions):
            # Check if memory has been built for this question
            if idx >= len(self.memory_list) or self.memory_list[idx] is None:
                logger.warning(f"Memory not built for question {idx}")
                answers.append("Error: Memory not built for this question.")
                continue

            # Build QA prompt
            prompt = TEMPLATE_QA.format(
                memory=self.memory_list[idx],
                question=question
            )

            try:
                # Use A-mem's LLM controller with temperature=0 for consistency
                response = self.llm_controller.get_completion(
                    prompt,
                    response_format=None,
                    temperature=0.0
                )
                answer = response.strip()
                answers.append(answer)

            except Exception as e:
                logger.error(f"Error answering question {idx}: {e}")
                answers.append("")

        logger.info(f"Answered {len(answers)} questions")
        return answers

    async def answer_question_async(self, questions: List[str]) -> List[str]:
        """
        Async version of answer_question.

        Args:
            questions: List of questions to answer

        Returns:
            List of answer strings
        """
        logger.info(f"Answering {len(questions)} questions (async)")

        answers = []

        for idx, question in enumerate(questions):
            # Check if memory has been built for this question
            if idx >= len(self.memory_list) or self.memory_list[idx] is None:
                logger.warning(f"Memory not built for question {idx}")
                answers.append("Error: Memory not built for this question.")
                continue

            # Build QA prompt
            prompt = TEMPLATE_QA.format(
                memory=self.memory_list[idx],
                question=question
            )

            try:
                # Use A-mem's LLM controller with temperature=0 for consistency
                response = self.llm_controller.get_completion(
                    prompt,
                    response_format=None,
                    temperature=0.0
                )
                answer = response.strip()
                answers.append(answer)

            except KeyboardInterrupt as e:
                raise e
            except Exception as e:
                logger.error(f"Error answering question {idx}: {e}")
                answers.append("")

        logger.info(f"Answered {len(answers)} questions (async)")
        return answers


def create_memagent_qa(
    num_questions: int,
    model: str,
    tokenizer,
    llm_backend: str = "openai",
    api_key: Optional[str] = None,
    **kwargs
) -> MemAgentQA:
    """
    Factory function to create MemAgent QA instance.

    Args:
        num_questions: Number of questions for this trajectory
        model: Model name
        tokenizer: Tokenizer for encoding
        llm_backend: LLM backend to use
        api_key: API key (optional)
        **kwargs: Additional arguments for MemAgentQA

    Returns:
        MemAgentQA instance
    """
    return MemAgentQA(
        num_questions=num_questions,
        model=model,
        tokenizer=tokenizer,
        llm_backend=llm_backend,
        api_key=api_key,
        **kwargs
    )
