# Sprint 6.5 uses the repo's .venv (Python 3.12 + PyTorch), not the system python3.
PY ?= ../.venv/bin/python
RUN ?= fineweb-124m
SHARDS ?= 4

.PHONY: setup test speed data smoke train export bpb dash

setup:
	$(PY) -m pip install -q torch tiktoken pyarrow huggingface_hub

test:
	$(PY) -W ignore -m unittest discover -s tests -v

# tokens/sec of YOUR model on this machine, and days per 1B / 2.5B tokens
speed:
	$(PY) benchmarks/speed.py

# FineWeb-Edu -> data/fineweb-edu/*.bin  (4 shards: ~2.9B tokens, ~8.6 GB download)
data:
	$(PY) data/prepare.py --shards $(SHARDS)

# 2 minutes, tiny model: proves the whole loop (data, resume, eval, export) works
smoke:
	$(PY) benchmarks/pretrain.py --run smoke --model tiny --tokens 4e6 \
	  --batch-tokens 32768 --micro 16 --ctx 128 --lr 3e-3 --eval-every 40

# The long run. caffeinate keeps the Mac awake; Ctrl-C saves, re-run resumes.
train:
	caffeinate -dimsu $(PY) benchmarks/pretrain.py --run $(RUN)

# runs/$(RUN)/export/ from the latest checkpoint, mid-run is fine
export:
	$(PY) benchmarks/export_now.py --run $(RUN)

# live charts of runs/*/train.log at http://127.0.0.1:8100 (read-only, safe mid-run)
dash:
	$(PY) benchmarks/dashboard.py --run $(RUN)

# bits/byte vs OpenAI's GPT-2, both run by your Sprint 4 NumPy code
bpb:
	$(PY) benchmarks/bpb.py --run $(RUN)
