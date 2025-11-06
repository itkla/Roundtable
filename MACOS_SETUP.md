# macOS Setup Guide

Since you're on macOS, vLLM won't work (it requires Linux + CUDA). Here are your options:

## Option 1: API-Only Setup (Easiest - Recommended)

Use only cloud-based API models (no local installation needed):

```bash
# Install dependencies
pip install -r requirements.txt

# Set up API keys
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"

# Generate config
roundtable init-config

# Edit roundtable.yaml to remove the vLLM participant or use examples/api_only_config.yaml
cp examples/api_only_config.yaml roundtable.yaml

# Run discussion
roundtable discuss "Should we adopt microservices?"
```

## Option 2: Use Ollama for Local Models (macOS Compatible)

Ollama runs local models on macOS (CPU or Apple Silicon):

### Install Ollama

```bash
# Install Ollama
brew install ollama

# Start Ollama service
ollama serve &

# Pull a model (in a new terminal)
ollama pull llama2
# or
ollama pull mistral
# or
ollama pull codellama
```

### Install Roundtable

```bash
# Install dependencies
pip install -r requirements.txt

# Set API keys (if using API models too)
export OPENAI_API_KEY="your-openai-key"  # optional
export ANTHROPIC_API_KEY="your-anthropic-key"  # optional

# Use Ollama config
cp examples/ollama_config.yaml roundtable.yaml

# Run discussion
roundtable discuss "Should we adopt microservices?"
```

## Option 3: API-Only with Multiple Models

You can have multiple participants using the same API provider:

```yaml
roundtable:
  max_rounds: 3
  parallel_responses: true

participants:
  - name: "GPT-4 Analyst"
    role: "analyst"
    provider:
      type: "openai"
      model: "gpt-4-turbo-preview"
      api_key: "${OPENAI_API_KEY}"

  - name: "GPT-3.5 Critic"
    role: "critic"
    provider:
      type: "openai"
      model: "gpt-3.5-turbo"
      api_key: "${OPENAI_API_KEY}"

  - name: "Claude Opus Advocate"
    role: "advocate"
    provider:
      type: "anthropic"
      model: "claude-3-opus-20240229"
      api_key: "${ANTHROPIC_API_KEY}"

  - name: "Claude Sonnet Synthesizer"
    role: "synthesizer"
    provider:
      type: "anthropic"
      model: "claude-3-5-sonnet-20241022"
      api_key: "${ANTHROPIC_API_KEY}"
```

## Verification

Test your setup:

```bash
# Check Ollama is running (if using Ollama)
curl http://localhost:11434/api/tags

# Run a quick discussion
roundtable discuss "What is the capital of France?" --verbose
```

## Troubleshooting

### Ollama not responding
```bash
# Make sure Ollama is running
ollama serve

# Check if models are installed
ollama list

# Pull a model if needed
ollama pull llama2
```

### API key errors
```bash
# Make sure keys are set
echo $OPENAI_API_KEY
echo $ANTHROPIC_API_KEY

# Set them if empty
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

### Import errors
```bash
# Make sure all dependencies are installed
pip install -r requirements.txt

# If you see vllm errors, that's expected on macOS - just don't use vllm provider type
```
