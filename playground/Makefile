# Run from playground/. Two terminals: `make serve`, then `make webui`.
PY ?= ../.venv/bin/python
PORT ?= 8002
WEBUI_PORT ?= 8080
MODELS ?= gpt2,sprint3,fake

# gpt2 + sprint3-rx4k + fake behind one OpenAI-compatible server
serve:
	$(PY) server.py --port $(PORT) --models $(MODELS)

# Open WebUI (Python 3.11, installed and cached by uv on first run; it's big)
webui:
	DATA_DIR=$(CURDIR)/.open-webui \
	OPENAI_API_BASE_URL=http://127.0.0.1:$(PORT)/v1 OPENAI_API_KEY=none \
	ENABLE_PERSISTENT_CONFIG=False \
	ENABLE_OLLAMA_API=False WEBUI_AUTH=False \
	ENABLE_TITLE_GENERATION=False ENABLE_TAGS_GENERATION=False \
	ENABLE_FOLLOW_UP_GENERATION=False ENABLE_AUTOCOMPLETE_GENERATION=False \
	uvx --python 3.11 open-webui serve --port $(WEBUI_PORT)

.PHONY: serve webui
