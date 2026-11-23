#!/usr/bin/env python3
"""Forced SSH command: accepts only Lighthouse configuration on stdin."""
import json
import os
import sys
import tempfile
from pathlib import Path

directory = Path('/opt/lighthouse-ai/runtime')
allowed = {'OPENAI_API_KEY', 'LAB_AI_PROVIDER', 'LAB_AI_BASE_URL', 'LAB_AI_CHAT_MODEL', 'LAB_AI_EMBED_MODEL', 'LAB_AI_TEMPERATURE', 'LAB_AI_SERVICE_TOKEN'}
required = allowed - {'LAB_AI_TEMPERATURE'}
try:
    raw = sys.stdin.buffer.read(65537)
    if len(raw) > 65536:
        raise ValueError()
    config = json.loads(raw)
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError()
    if any(not isinstance(v, str) for v in config.values()):
        raise ValueError()
    if any(not config.get(k) for k in required):
        raise ValueError()
    fd, name = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(config, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(name, 0o444)
        os.replace(name, directory / 'runtime.json')
    finally:
        if os.path.exists(name):
            os.unlink(name)
except Exception:
    sys.exit('Invalid runtime configuration or unavailable destination')
print('Configuration installed')
