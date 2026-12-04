"""Verify selected local weights and real HTTP streaming through the Vite proxy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import httpx

from data.prepare_general_technical import prompt
from data.prepare_wikitext_pilot import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frontend',default='http://127.0.0.1:5173')
    parser.add_argument('--backend',default='http://127.0.0.1:8003')
    args=parser.parse_args()
    output=Path('evaluation/results/qa_serving/local_verification.json')
    if output.exists():raise ValueError('Preserve the original verification receipt')
    selected=json.loads(Path('evaluation/results/qa_serving/selection.json').read_text())
    assert sha(selected['checkpoint'])==selected['checkpoint_sha256']
    proxy=args.frontend.rstrip('/')+'/api'
    with httpx.Client(timeout=120) as client:
        health=client.get(args.backend+'/health/ready');health.raise_for_status()
        assert health.json()['status']=='ready'
        response=client.get(proxy+'/model');response.raise_for_status();model=response.json()
        assert Path(model['checkpoint']).resolve()==Path(selected['checkpoint']).resolve()
        assert model['checkpoint_metadata']['qa_finetuned'] is True
        assert model['parameters']==13_891_584 and model['config']['vocab_size']==8192

        def stream(question,cancel=False):
            body=dict(prompt=prompt(question),max_new_tokens=96,temperature=0.,top_p=1.,
                      repetition_penalty=1.,use_technical_retrieval=False,use_techqa_retrieval=False)
            started=time.perf_counter();first=None;last=None;events=0
            with client.stream('POST',proxy+'/generate/stream',json=body) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith('data: '):continue
                    event=json.loads(line[6:]);assert 'error' not in event,event
                    if first is None:first=time.perf_counter()-started
                    last=event;events+=1
                    if cancel:break
            assert last is not None
            if cancel:
                assert not last['done'],'Chosen cancellation prompt ended before disconnect'
                return dict(question=question,client_disconnected_after_first_event=True,first_event=last)
            assert last['done'] and last['metrics']['generated_tokens']>0
            assert last['metrics']['finish_reason'] not in ['retrieval','retrieval_abstention']
            regular=client.post(proxy+'/generate',json=body);regular.raise_for_status()
            assert regular.json()['text']==last['text'],'Streaming and non-streaming text differ'
            return dict(question=question,text=last['text'],metrics=last['metrics'],events=events,
                        observed_first_event_seconds=first,stream_matches_nonstream=True)

        questions=['hi','What is Python?','How do I parse a JSON string in Python?']
        with ThreadPoolExecutor(max_workers=3) as pool:
            concurrent=list(pool.map(stream,questions))
        cancellation=stream('Explain the difference between a process and a thread.',cancel=True)
        after_cancel=stream('What is an API?')
        chat_body=dict(messages=[dict(role='user',content='What is an API?')],temperature=0.,top_p=1.)
        native_chat=client.post(proxy+'/chat',json=dict(**chat_body,max_new_tokens=96));native_chat.raise_for_status()
        compatible_chat=client.post(proxy+'/v1/chat/completions',json=dict(**chat_body,model=model['name'],max_tokens=96));compatible_chat.raise_for_status()
        assert native_chat.json()['content']==after_cancel['text']
        assert compatible_chat.json()['choices'][0]['message']['content']==after_cancel['text']
        ready_after=client.get(args.backend+'/health/ready');ready_after.raise_for_status()
        assert ready_after.json()['status']=='ready'
        metrics=client.get(args.backend+'/metrics');metrics.raise_for_status()
        assert 'minigpt_http_requests_total' in metrics.text
        result=dict(frontend=args.frontend,backend=args.backend,model=model,
            checkpoint_sha256=selected['checkpoint_sha256'],ready=health.json(),
            concurrent_streams=concurrent,cancellation=cancellation,followup_after_cancel=after_cancel,
            native_chat_matches_generate=True,openai_chat_matches_generate=True,
            ready_after_cancel=ready_after.json(),prometheus_reachable=True,
            scope='Small real HTTP smoke check on CPU through the frontend proxy; not a load benchmark or general QA accuracy test. Disconnect/followup is observed over HTTP, not direct scheduler-memory inspection. Weight hash is verified on disk against the frozen serving choice before checking the independently launched server path/metadata.')
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
