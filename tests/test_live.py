import pytest
from fastapi.testclient import TestClient
from lab_ai.live import LiveRequest,select_live
from lab_ai.llm import HashEmbedder
from lab_ai.server import create_app

class Model:
    def __init__(self,step):self.step=step
    def embed(self,texts):return HashEmbedder().embed(texts)
    def chat_json(self,**kwargs):return {'stepId':self.step,'explanation':'Klik Simpan.'}

def request():
    return LiveRequest.model_validate({'question':'Bagaimana menyimpan dokumen?','steps':[{'stepId':'one','seq':1,'event':'click','target':{'automationId':'save','name':'Simpan','controlType':'Button'}}],'visibleNames':['Simpan']})

def test_selects_only_supplied_recording():
    assert select_live(request(),Model('one'))['stepId']=='one'
    with pytest.raises(ValueError):select_live(request(),Model('another-group-step'))
    assert select_live(request(),Model(None))['stepId'] is None

def test_service_requires_token(monkeypatch):
    monkeypatch.setenv('LAB_AI_SERVICE_TOKEN','test-only-service-token')
    client=TestClient(create_app())
    assert client.get('/healthz').status_code==200
    assert client.post('/guide',json=request().model_dump()).status_code==401
    assert client.post('/answer',json={}).status_code==401
