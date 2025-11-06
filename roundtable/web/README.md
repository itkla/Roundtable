# Roundtable Web UI

A real-time web interface for watching Roundtable AI discussions unfold.

## Installation

Install the web dependencies:

```bash
pip install fastapi uvicorn websockets jinja2
```

Or install all dependencies from requirements.txt:

```bash
pip install -r requirements.txt
```

## Running the Web UI

1. Make sure you have your API keys set:
   ```bash
   export OPENROUTER_API_KEY="your-api-key-here"
   export OPENAI_API_KEY=""
   ...etc
   ```

2. Start the web server:
   ```bash
   python -m roundtable.web.server
   ```

3. Open your browser to: http://localhost:8000

## Configuration

By default, the web UI uses the `examples/openrouter_free_config.yaml` configuration. This includes:

- **Smart free-to-paid fallback**: Free models automatically use paid credits when free tier is exhausted
- **Multiple fallback providers**: OpenRouter → Groq → OpenAI
- **3 discussion rounds** with parallel participant responses

You can customize the configuration by modifying `roundtable/web/server.py` to use a different config file.

## Technical Details

### WebSocket Events

The server sends these event types:

- `status`: General status updates
- `discussion_start`: Discussion begins with participant list
- `round_start`: A new round begins
- `participant_response`: A participant responds (includes role, content, provider, model)
- `round_end`: Round completes
- `verdict_start`: Verdict synthesis begins
- `verdict`: Final verdict (includes confidence, key_points, reasoning, content)
- `discussion_end`: Discussion completes
- `error`: Error occurred

## Customization

### Adding Custom Roles

Edit the `roleColors` and `roleEmojis` objects in `index.html` to add visual styles for custom participant roles.

### Changing Configuration

Modify line 44 in `server.py` to use a different config file:

```python
default_config = Path("path/to/your/config.yaml")
```
