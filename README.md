# Roundtable

A multi-LLM collaborative discussion and analysis system that brings together different AI models to analyze topics and reach consensus verdicts.

## Installation

### macOS / No GPU Setup

```bash
# Install dependencies (without vLLM)
pip install -r requirements.txt

# Optional: Install Ollama for local models
brew install ollama
ollama serve &
ollama pull llama2
```

**Note**: vLLM requires Linux + CUDA GPU. On macOS, use Ollama for local models or stick with API providers.
See [MACOS_SETUP.md](MACOS_SETUP.md) for detailed instructions.

### Linux with GPU (vLLM)

```bash
# Install dependencies including vLLM
pip install -r requirements.txt
pip install 'roundtable[vllm]'
```

## Quick Start

### 1. Set up API keys (if using API providers)

**Option A: Using .env file (Recommended)**

```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your actual API keys
# The file is automatically loaded and gitignored
```

Your `.env` file should look like:
```bash
OPENAI_API_KEY=sk-your-actual-key-here
ANTHROPIC_API_KEY=sk-ant-your-actual-key-here
GROQ_API_KEY=gsk_your-actual-key-here
OPENROUTER_API_KEY=sk-or-your-actual-key-here
```

**Option B: Using environment variables**

```bash
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
export GROQ_API_KEY="your-groq-key"  # Get free key at https://console.groq.com
export OPENROUTER_API_KEY="your-openrouter-key"  # Get key at https://openrouter.ai/keys
```

### 2. Generate a configuration file

```bash
roundtable init-config
```

This creates a `roundtable.yaml` file with example participants.

### 3. Run a discussion

```bash
roundtable discuss "Should we adopt microservices architecture?"
```

## Configuration

### Supported Providers

| Provider | Type | Cost | Speed | Setup |
|----------|------|------|-------|-------|
| **Groq** | API | Free tier available | Ultra-fast | Get key at [console.groq.com](https://console.groq.com) |
| **OpenRouter** | API | Free & paid models | Fast | Get key at [openrouter.ai](https://openrouter.ai/keys) |
| **OpenAI** | API | Pay-per-use ($0.15-$60/1M tokens) | Fast | Get key at [platform.openai.com](https://platform.openai.com) |
| **Anthropic** | API | Pay-per-use ($0.80-$15/1M tokens) | Fast | Get key at [console.anthropic.com](https://console.anthropic.com) |
| **Ollama** | Local | Free | Medium | Install locally ([ollama.ai](https://ollama.ai)) |
| **vLLM** | Local | Free | Fast (GPU required) | Requires Linux + CUDA GPU |

Example `roundtable.yaml`:

```yaml
roundtable:
  max_rounds: 3
  parallel_responses: true

participants:
  - name: "GPT-5 Analyst"
    role: "analyst"
    provider:
      type: "openai"
      model: "gpt-5"
      api_key: "${OPENAI_API_KEY}"
    temperature: 0.7

  - name: "Claude Critic"
    role: "critic"
    provider:
      type: "anthropic"
      model: "claude-4-5-sonnet"
      api_key: "${ANTHROPIC_API_KEY}"
    temperature: 0.8

  - name: "Groq Llama Advocate"
    role: "advocate"
    provider:
      type: "groq"
      model: "llama-3.3-70b-versatile"
      api_key: "${GROQ_API_KEY}"
    temperature: 0.9
```

## Participant Roles

- **Analyst**: Breaks down complex topics, identifies patterns, provides data-driven insights
- **Critic**: Identifies weaknesses, challenges assumptions, plays devil's advocate
- **Advocate**: Finds strengths, explores possibilities, argues in favor of promising ideas
- **Moderator**: Guides conversation, ensures all viewpoints are heard
- **Synthesizer**: Finds common ground, integrates perspectives, helps reach consensus

## Usage Examples

### Example Configurations

The `examples/` directory contains several ready-to-use configurations:

- **`openrouter_free_config.yaml`**: 100% free models via OpenRouter (Llama, Gemma, Mistral, Phi)
- **`groq_config.yaml`**: Free tier with Groq API (ultra-fast, no cost)
- **`openrouter_config.yaml`**: Premium models via OpenRouter (Claude, GPT-4, Gemini, Llama)
- **`ultra_budget_config.yaml`**: Mix of Groq free tier + cheap OpenAI/Anthropic models
- **`budget_config.yaml`**: Cheapest OpenAI and Anthropic models
- **`api_only_config.yaml`**: OpenAI and Anthropic premium models
- **`ollama_config.yaml`**: Local models via Ollama (macOS compatible)
- **`mixed_config.yaml`**: Combination of local vLLM and API models (Linux + GPU)

To use any example:
```bash
cp examples/groq_config.yaml roundtable.yaml
export GROQ_API_KEY="your-key"
roundtable discuss "Your topic here"
```

### Basic discussion

```bash
roundtable discuss "What are the implications of AI in healthcare?"
```

### With additional context

```bash
roundtable discuss "Should we migrate to Kubernetes?" \
  --context "Current infrastructure: 20 microservices on EC2, team of 5 engineers"
```

### Save output to file

```bash
roundtable discuss "Evaluate this product idea" --output results.json
```

### Verbose mode (show full discussion)

```bash
roundtable discuss "Technical debt vs new features" --verbose
```

### Custom config file

```bash
roundtable discuss "Topic" --config my-custom-config.yaml
```

## Programmatic Usage

```python
import asyncio
from roundtable.core import Roundtable, Participant, ParticipantRole
from roundtable.providers.openai_provider import OpenAIProvider
from roundtable.providers.vllm_provider import VLLMProvider

async def main():
    # Create participants
    participants = [
        Participant(
            name="GPT-4 Analyst",
            provider=OpenAIProvider(model_name="gpt-4-turbo-preview"),
            role=ParticipantRole.ANALYST,
        ),
        Participant(
            name="Local Llama Critic",
            provider=VLLMProvider(model_name="meta-llama/Llama-2-13b-chat-hf"),
            role=ParticipantRole.CRITIC,
        ),
    ]
    
    # Create roundtable
    roundtable = Roundtable(
        participants=participants,
        max_rounds=3,
        parallel_responses=True,
    )
    
    # Conduct discussion
    discussion = await roundtable.discuss(
        topic="Should we adopt GraphQL?",
        context="Currently using REST APIs"
    )
    
    # Get verdict
    verdict = await roundtable.synthesize_verdict(topic="Should we adopt GraphQL?")
    
    print(f"Conclusion: {verdict.conclusion}")
    print(f"Confidence: {verdict.confidence:.0%}")

asyncio.run(main())
```

## Project Structure

```
Roundtable/
├── roundtable/
│   ├── __init__.py
│   ├── cli/              # CLI interface
│   │   ├── __init__.py
│   │   └── main.py
│   ├── config/           # Configuration management
│   │   ├── __init__.py
│   │   └── config.py
│   ├── core/             # Core discussion logic
│   │   ├── __init__.py
│   │   ├── models.py
│   │   ├── participant.py
│   │   └── roundtable.py
│   └── providers/        # LLM provider integrations
│       ├── __init__.py
│       ├── base.py
│       ├── vllm_provider.py
│       ├── openai_provider.py
│       └── anthropic_provider.py
├── examples/             # Example configurations and scripts
├── tests/                # Test suite
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.9+
- For local models: GPU with CUDA support (recommended)
- For API models: Valid API keys

## Advanced Configuration

### Groq Configuration (Free & Fast)

```yaml
participants:
  - name: "Groq Llama 3.3"
    role: "analyst"
    provider:
      type: "groq"
      model: "llama-3.3-70b-versatile"  # or llama-3.1-8b-instant for faster responses
      api_key: "${GROQ_API_KEY}"
    temperature: 0.7
```

### OpenRouter Configuration (100+ Models)

```yaml
participants:
  - name: "Claude via OpenRouter"
    role: "analyst"
    provider:
      type: "openrouter"
      model: "anthropic/claude-4.5-sonnet"
      api_key: "${OPENROUTER_API_KEY}"
    temperature: 0.7
```

**Popular OpenRouter models:**
- **Free models**: `meta-llama/llama-3.1-8b-instruct:free`, `google/gemma-2-9b-it:free`, `mistralai/mistral-7b-instruct:free`
- **Premium models**: `anthropic/claude-3.4-sonnet`, `openai/gpt-5`, `google/gemini-pro-3.5`
- **Open source**: `meta-llama/llama-3.1-70b-instruct`, `mistralai/mixtral-8x7b-instruct`, `microsoft/phi-3-medium-128k-instruct`

Browse all models at: https://openrouter.ai/models

### Custom System Prompts

```yaml
participants:
  - name: "Custom Analyst"
    role: "analyst"
    system_prompt: |
      You are a senior software architect with 15 years of experience.
      Focus on scalability and maintainability in your analysis.
    provider:
      type: "openai"
      model: "gpt-5"
```

### vLLM Configuration

```yaml
participants:
  - name: "Local Model"
    role: "advocate"
    provider:
      type: "vllm"
      model: "meta-llama/Llama-2-70b-chat-hf"
      tensor_parallel_size: 4        # Use 4 GPUs
      gpu_memory_utilization: 0.95   # Use 95% of GPU memory
```

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

## License

MIT License

## Acknowledgments

- Built with [vLLM](https://github.com/vllm-project/vllm) for efficient local model inference
- Uses [Typer](https://typer.tiangolo.com/) for CLI and [Rich](https://rich.readthedocs.io/) for beautiful terminal output
