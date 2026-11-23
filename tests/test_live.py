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

class StreamingModel(Model):
    def stream_text(self, **kwargs):
        yield 'Klik '
        yield 'Simpan.'


def test_stream_validates_selection_before_text():
    from lab_ai.live import stream_live
    events = stream_live(request(), StreamingModel('one'))
    assert next(events) == {'type':'selection','stepId':'one'}
    assert next(events) == {'type':'delta','text':'Klik '}
    assert next(events) == {'type':'delta','text':'Simpan.'}
    assert next(events) == {'type':'done'}
    with pytest.raises(ValueError):
        list(stream_live(request(), StreamingModel('foreign')))
    assert list(stream_live(request(), StreamingModel(None)))[0]['type'] == 'error'


def test_stream_http_auth_and_midstream_failure(monkeypatch):
    import lab_ai.server as server
    class Broken(StreamingModel):
        def stream_text(self, **kwargs):
            yield 'Klik '
            raise RuntimeError('private provider detail')
    monkeypatch.setenv('LAB_AI_SERVICE_TOKEN','test-only')
    monkeypatch.setattr(server, 'OpenAILLM', lambda cfg: Broken('one'))
    client = TestClient(create_app())
    assert client.post('/guide/stream',json=request().model_dump()).status_code == 401
    response=client.post('/guide/stream',json=request().model_dump(),headers={'Authorization':'Bearer test-only'})
    import json
    events=[json.loads(line) for line in response.text.splitlines()]
    assert [e['type'] for e in events] == ['selection','delta','error']
    assert 'private provider detail' not in response.text


def test_repeated_events_keep_cross_app_candidate():
    import json
    steps=[{'stepId':str(i),'seq':i+1,'process':'editor','event':'click','target':{'automationId':'save','name':'Save','controlType':'Button'}} for i in range(132)]
    steps.append({'stepId':'export','seq':133,'process':'other-app','event':'click','target':{'automationId':'export','name':'Export report','controlType':'Button'}})
    class Inspect(Model):
        def embed(self,texts):return [[1,0] for _ in texts]
        def chat_json(self,**kwargs):
            candidates=json.loads(kwargs['user'])['candidates']
            assert 'export' in {s['stepId'] for s in candidates}
            return {'stepId':'export','explanation':'Buka aplikasi lainnya.'}
    req=LiveRequest(question='Export report',steps=steps,activeProcess='editor',visibleNames=['Save'])
    assert select_live(req,Inspect('export'))['stepId']=='export'


def test_equivalent_target_prefers_active_app_but_unique_cross_app_stays():
    base=request().steps[0].model_dump()
    req=LiveRequest(question='Simpan',activeProcess='editor',steps=[{**base,'stepId':'other','process':'other'},{**base,'stepId':'active','process':'editor'}])
    assert select_live(req,Model('other'))['stepId']=='active'
    req.steps[1].target.automationId='different'
    assert select_live(req,Model('other'))['stepId']=='other'
