import json
import os
from pathlib import Path
import uvicorn

config=json.loads(Path('/run/lighthouse-ai/runtime.json').read_text())
allowed={'OPENAI_API_KEY','LAB_AI_PROVIDER','LAB_AI_BASE_URL','LAB_AI_CHAT_MODEL','LAB_AI_EMBED_MODEL','LAB_AI_TEMPERATURE','LAB_AI_SERVICE_TOKEN'}
if set(config)-allowed or not all(isinstance(v,str) for v in config.values()):
    raise RuntimeError('Invalid runtime configuration')
for key in allowed-{'LAB_AI_TEMPERATURE'}:
    if not config.get(key):raise RuntimeError('Missing runtime configuration: '+key)
os.environ.update(config)
uvicorn.run('lab_ai.server:app',host='0.0.0.0',port=8100)
