"""Catalog provenance, abstention and HTTP integration checks."""
import json

import pytest
from fastapi.testclient import TestClient

from data.technical_retrieval import TechnicalRetriever
from api.server import create_app
from evaluation.test_production_api import artifacts


def test_catalog_canonical_lookup_and_unknown():
    retriever=TechnicalRetriever.load('data/technical_catalog.json')
    for row in retriever.records:
        hit=retriever.search(row['question'])
        assert not hit['abstained'] and hit['source_id']==row['id']
        assert hit['answer']==row['answer'] and hit['source_url']==row['source_url']
    assert retriever.search('What is the administrator password?')['abstained']
    assert retriever.search('How can I repair an alien spacecraft engine?')['abstained']
    assert retriever.search('How do I call json.loads?')['source_id']=='python_json:0'


def test_api_catalog_answer_and_safe_miss(artifacts):
    with TestClient(create_app(**artifacts,requests_per_minute=0)) as client:
        assert client.get('/model').json()['technical_retrieval_available']
        # Fixture's tokenizer has a short context; the first query fits it.
        body={'prompt':'json loads','max_new_tokens':2,'use_technical_retrieval':True}
        response=client.post('/generate',json=body)
        assert response.status_code==200,response.text
        result=response.json()
        assert result['retrieval']['matched'] and result['metrics']['generated_tokens']==0
        assert result['retrieval']['source_url'].startswith('https://docs.python.org/')
        miss=client.post('/generate',json={**body,'prompt':'alien spacecraft repair'}).json()
        assert miss['retrieval']['abstained'] and not miss['retrieval']['matched']
        with client.stream('POST','/generate/stream',json=body) as stream:
            events=[json.loads(line[6:]) for line in stream.iter_lines() if line.startswith('data: ')]
        assert events[-1]['done'] and events[-1]['metrics']['finish_reason']=='retrieval'
