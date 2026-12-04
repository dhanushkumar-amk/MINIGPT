"""Production HTTP contracts using temporary local model artifacts."""
import json

import pytest
import torch
from fastapi.testclient import TestClient

from api.server import create_app
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer


@pytest.fixture
def artifacts(tmp_path):
    tokenizer = BytePairTokenizer()
    tokenizer.train(['hello world technical answer test'], vocab_size=300)
    path = tmp_path/'tokenizer.json'
    tokenizer.save(path)
    config = GPTConfig(name='test-model', vocab_size=tokenizer.vocab_size, context_length=64,
        hidden_size=16, num_layers=1, num_heads=2, intermediate_size=32, dropout=0)
    import yaml
    config_path = tmp_path/'config.yaml'
    config_path.write_text(yaml.safe_dump({'model': config.to_dict()}))
    checkpoint = tmp_path/'model.pt'
    torch.save({'model_state_dict': GPTModel(config).state_dict(), 'model_config': config.to_dict()}, checkpoint)
    return dict(checkpoint_path=checkpoint, tokenizer_path=path, model_config_path=config_path, device_name='cpu')


def test_auth_rate_readiness_and_metrics(artifacts):
    app = create_app(**artifacts, api_keys=['test-secret'], requests_per_minute=2)
    with TestClient(app) as client:
        assert client.get('/health/live').status_code == 200
        assert client.get('/health/ready').status_code == 200
        assert client.get('/v1/models').status_code == 401
        headers = {'Authorization': 'Bearer test-secret'}
        assert client.get('/v1/models', headers=headers).status_code == 200
        metrics = client.get('/metrics', headers=headers)
        assert metrics.status_code == 200 and 'minigpt_http_requests_total' in metrics.text
        response = client.get('/v1/models', headers=headers)
        assert response.status_code == 429 and int(response.headers['retry-after']) > 0
    with TestClient(create_app(**artifacts, requests_per_minute=0)) as client:
        response = client.post('/generate', content=b'x'*1048577)
        assert response.status_code == 413


@pytest.mark.parametrize('chat', [False, True])
def test_completion_usage_stream_and_validation(artifacts, chat):
    app = create_app(**artifacts, requests_per_minute=0)
    with TestClient(app) as client:
        path = '/v1/chat/completions' if chat else '/v1/completions'
        body = dict(model='test-model', max_tokens=3, temperature=0)
        body.update({'messages': [{'role': 'user', 'content': 'hello'}]} if chat else {'prompt': 'hello'})
        result = client.post(path, json=body)
        assert result.status_code == 200, result.text
        response = result.json()
        assert response['usage']['total_tokens'] == response['usage']['prompt_tokens'] + response['usage']['completion_tokens']
        assert response['choices'][0]['finish_reason'] in ('stop', 'length')
        body['stream'] = True
        with client.stream('POST', path, json=body) as stream:
            lines = [line[6:] for line in stream.iter_lines() if line.startswith('data: ')]
        assert lines[-1] == '[DONE]'
        events = [json.loads(line) for line in lines[:-1]]
        actual = ''.join(event['choices'][0]['delta'].get('content', '') if chat else event['choices'][0]['text'] for event in events)
        expected = response['choices'][0]['message']['content'] if chat else response['choices'][0]['text']
        assert actual == expected
        assert events[-1]['choices'][0]['finish_reason'] in ('stop', 'length')
        assert client.post(path, json={**body, 'model': 'unknown'}).status_code == 404
        assert client.post(path, json={**body, 'n': 2}).status_code == 422
        assert client.post(path, json={**body, 'tools': []}).status_code == 422
        assert client.post(path, json={**body, 'max_tokens': -1}).status_code == 422
        metrics = client.get('/metrics').text
        assert 'minigpt_output_tokens_total' in metrics


def test_not_ready_without_lifespan(artifacts):
    client = TestClient(create_app(**artifacts))
    assert client.get('/health/live').status_code == 200
    assert client.get('/health/ready').status_code == 503


@pytest.mark.parametrize('path', ['/chat','/v1/chat/completions'])
@pytest.mark.parametrize('qa_finetuned', [True,False])
def test_chat_routes_match_checkpoint_training_template(artifacts,path,qa_finetuned):
    app=create_app(**artifacts,requests_per_minute=0)
    tokenizer=BytePairTokenizer.load(artifacts['tokenizer_path'])
    with TestClient(app) as client:
        app.state.model_info={'qa_finetuned':qa_finetuned}
        submitted=[];original=app.state.scheduler.submit
        def capture(ids,options):
            submitted.append(ids[0].tolist())
            return original(ids,options)
        app.state.scheduler.submit=capture
        body=dict(messages=[dict(role='user',content='hello')],temperature=0)
        body.update(dict(model='test-model',max_tokens=1) if path.startswith('/v1') else dict(max_new_tokens=1))
        response=client.post(path,json=body)
        assert response.status_code==200,response.text
        expected='<bos>\n<user>\nhello\n<assistant>\n' if qa_finetuned else '<user> hello\n<assistant>'
        assert submitted==[tokenizer.encode(expected)]


@pytest.mark.parametrize('reason', ['eos', 'length', 'context_length'])
def test_native_stream_reports_actual_stop_reason_and_throughput(artifacts, monkeypatch, reason):
    tokenizer = BytePairTokenizer.load(artifacts['tokenizer_path'])
    token = tokenizer.special_to_id['<eos>'] if reason == 'eos' else tokenizer.encode('x')[0]
    monkeypatch.setattr('inference.scheduler._sample_next',
        lambda logits, sequences, **kwargs: torch.tensor([token], device=logits.device))
    # Leave only one position in the actual model context for this stop path.
    text = 'x'*63 if reason == 'context_length' else 'x'
    assert len(tokenizer.encode(text)) == (63 if reason == 'context_length' else 1)
    app = create_app(**artifacts, requests_per_minute=0)
    with TestClient(app) as client:
        with client.stream('POST', '/generate/stream', json={
            'prompt':text, 'max_new_tokens':8 if reason == 'context_length' else 1,
            'temperature':0}) as response:
            events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith('data: ')]
        assert response.status_code == 200
        assert events[-1]['done']
        metrics = events[-1]['metrics']
        assert metrics['finish_reason'] == reason
        assert metrics['generated_tokens'] == 1
        assert metrics['tokens_per_second'] > 0
