"""LLM client for OpenAI-compatible APIs (vLLM, HuggingFace, OpenRouter, etc.)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from openai import OpenAI, APIConnectionError, APITimeoutError, APIStatusError

from evidenceqa.errors import ErrorCode, EvidenceQAError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Provider presets - base URLs and default models
PROVIDER_PRESETS = {
    "vllm": {
        "base_url": "http://localhost:8000/v1",
        "model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
        "api_key_env": None,  # vLLM uses dummy key
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "nvidia/nemotron-3-nano-30b-a3b:free",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "api_key_env": "TOGETHER_API_KEY",
    },
    "fireworks": {
        "base_url": "https://api.fireworks.ai/inference/v1",
        "model": "accounts/fireworks/models/nemotron-nano-3-30b-a3b",
        "api_key_env": "FIREWORKS_API_KEY",
    },
}

# Default configuration
DEFAULT_PROVIDER = "openrouter"  # Free tier available
DEFAULT_BASE_URL = PROVIDER_PRESETS[DEFAULT_PROVIDER]["base_url"]
DEFAULT_API_KEY = "dummy"  # Placeholder, will be replaced by env var
DEFAULT_MODEL = PROVIDER_PRESETS[DEFAULT_PROVIDER]["model"]
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_TOKENS = 4096


@dataclass
class LLMConfig:
    """Configuration for LLM client.

    Attributes:
        base_url: vLLM server URL.
        api_key: API key (can be dummy for vLLM).
        model: Model name/path.
        timeout: Request timeout in seconds.
        max_tokens: Maximum tokens in response.
        temperature: Sampling temperature.
    """

    base_url: str = DEFAULT_BASE_URL
    api_key: str = DEFAULT_API_KEY
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.0  # Deterministic by default


class LLMClient:
    """Client for vLLM OpenAI-compatible API.

    Wraps the OpenAI SDK to communicate with vLLM server.
    """

    def __init__(self, config: LLMConfig | None = None) -> None:
        """Initialize LLM client.

        Args:
            config: LLM configuration. Uses defaults if not provided.
        """
        self.config = config or LLMConfig()
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        """Get or create OpenAI client."""
        if self._client is None:
            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout,
            )
        return self._client

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate a response from the LLM.

        Args:
            system_prompt: System message content.
            user_message: User message content.
            max_tokens: Override max tokens.
            temperature: Override temperature.

        Returns:
            Generated text response.

        Raises:
            EvidenceQAError: If API call fails.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature if temperature is not None else self.config.temperature,
            )

            # Extract response text
            logger.debug(f"API response: {response}")

            if response.choices:
                choice = response.choices[0]
                logger.debug(f"Choice: finish_reason={choice.finish_reason}, message={choice.message}")

                if choice.message.content:
                    return choice.message.content

                # Check for refusal or content filter
                if hasattr(choice.message, 'refusal') and choice.message.refusal:
                    raise EvidenceQAError(
                        ErrorCode.MODEL_SERVER_ERROR,
                        error_message=f"Model refused: {choice.message.refusal}",
                    )

                # Handle finish_reason: length with empty content
                if choice.finish_reason == "length":
                    logger.warning(f"Empty content with finish_reason: {choice.finish_reason}")
                    raise EvidenceQAError(
                        ErrorCode.MODEL_SERVER_ERROR,
                        error_message="Model hit token limit before generating response. "
                                      "Try reducing --max-evidence-tokens or --top-k.",
                    )
                elif choice.finish_reason:
                    logger.warning(f"Empty content with finish_reason: {choice.finish_reason}")

            raise EvidenceQAError(
                ErrorCode.INVALID_RESPONSE,
                missing_fields=["message content"],
            )

        except APIConnectionError as e:
            logger.error(f"Connection error: {e}")
            raise EvidenceQAError(
                ErrorCode.MODEL_SERVER_UNAVAILABLE,
                server_url=self.config.base_url,
            ) from e

        except APITimeoutError as e:
            logger.error(f"Timeout error: {e}")
            raise EvidenceQAError(
                ErrorCode.MODEL_SERVER_TIMEOUT,
                timeout_seconds=self.config.timeout,
            ) from e

        except APIStatusError as e:
            logger.error(f"API error: {e}")
            raise EvidenceQAError(
                ErrorCode.MODEL_SERVER_ERROR,
                error_message=str(e),
            ) from e

    def check_health(self) -> bool:
        """Check if the vLLM server is healthy.

        Returns:
            True if server is responsive.
        """
        try:
            # Try to list models as a health check
            self.client.models.list()
            return True
        except Exception as e:
            logger.debug(f"Health check failed: {e}")
            return False

    def get_model_info(self) -> dict | None:
        """Get information about the configured model.

        Returns:
            Model info dict or None if unavailable.
        """
        try:
            models = self.client.models.list()
            for model in models.data:
                if model.id == self.config.model:
                    return {
                        "id": model.id,
                        "object": model.object,
                        "created": model.created,
                        "owned_by": model.owned_by,
                    }
            return None
        except Exception as e:
            logger.debug(f"Failed to get model info: {e}")
            return None


class MockLLMClient:
    """Mock LLM client for testing.

    Returns predefined responses without making API calls.
    """

    def __init__(self, responses: list[str] | None = None) -> None:
        """Initialize mock client.

        Args:
            responses: List of responses to return in order.
        """
        self.responses = responses or []
        self.call_count = 0
        self.calls: list[tuple[str, str]] = []

    def set_response(self, response: str) -> None:
        """Set next response to return.

        Args:
            response: Response text.
        """
        self.responses = [response]
        self.call_count = 0

    def set_responses(self, responses: list[str]) -> None:
        """Set multiple responses to return in sequence.

        Args:
            responses: List of response texts.
        """
        self.responses = responses
        self.call_count = 0

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Return mock response.

        Args:
            system_prompt: System message (logged).
            user_message: User message (logged).
            max_tokens: Ignored.
            temperature: Ignored.

        Returns:
            Next mock response.

        Raises:
            IndexError: If no responses configured.
        """
        self.calls.append((system_prompt, user_message))

        if not self.responses:
            # Return a valid default response
            return '{"answer": "Mock answer", "citations": [], "missing_info": [], "confidence": "low"}'

        response = self.responses[self.call_count % len(self.responses)]
        self.call_count += 1
        return response

    def check_health(self) -> bool:
        """Always returns True for mock client."""
        return True

    def get_model_info(self) -> dict:
        """Return mock model info."""
        return {
            "id": "mock-model",
            "object": "model",
            "created": 0,
            "owned_by": "test",
        }


def create_client(
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    model: str = DEFAULT_MODEL,
    timeout: float = DEFAULT_TIMEOUT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
) -> LLMClient:
    """Create an LLM client with specified configuration.

    Args:
        base_url: API server URL.
        api_key: API key.
        model: Model name.
        timeout: Request timeout.
        max_tokens: Maximum response tokens.
        temperature: Sampling temperature.

    Returns:
        Configured LLMClient.
    """
    config = LLMConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return LLMClient(config)


def create_client_from_provider(
    provider: str,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
) -> LLMClient:
    """Create an LLM client from a provider preset.

    Supported providers:
    - openrouter: Free tier available, no GPU needed
    - together: Together AI API
    - fireworks: Fireworks AI API
    - vllm: Local vLLM server

    Args:
        provider: Provider name (openrouter, together, fireworks, vllm).
        api_key: API key (if None, reads from environment).
        model: Model override (if None, uses provider default).
        timeout: Request timeout.
        max_tokens: Maximum response tokens.
        temperature: Sampling temperature.

    Returns:
        Configured LLMClient.

    Raises:
        ValueError: If provider is not recognized.
    """
    if provider not in PROVIDER_PRESETS:
        available = ", ".join(PROVIDER_PRESETS.keys())
        raise ValueError(f"Unknown provider '{provider}'. Available: {available}")

    preset = PROVIDER_PRESETS[provider]

    # Get API key from parameter, environment, or use dummy
    if api_key is None:
        env_var = preset.get("api_key_env")
        if env_var:
            api_key = os.environ.get(env_var, "")
            if not api_key:
                logger.warning(
                    f"API key not found in environment variable {env_var}. "
                    f"Set it with: export {env_var}=your_key"
                )
        else:
            api_key = "dummy"  # For vLLM

    config = LLMConfig(
        base_url=preset["base_url"],
        api_key=api_key or "dummy",
        model=model or preset["model"],
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return LLMClient(config)


def get_available_providers() -> list[str]:
    """Get list of available provider names.

    Returns:
        List of provider names.
    """
    return list(PROVIDER_PRESETS.keys())
