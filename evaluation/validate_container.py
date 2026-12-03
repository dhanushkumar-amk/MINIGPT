"""Validate a built CPU image with a read-only checkpoint and ephemeral API key."""
import argparse
import json
import os
import secrets
import subprocess
import time
import uuid
from pathlib import Path

import httpx


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',default='minigpt:validation')
    parser.add_argument('--checkpoint',default='experiments/quality_full/minigpt-medium_sft_checkpoint.pt')
    parser.add_argument('--output',default='evaluation/results/production/container_validation.json')
    args=parser.parse_args()
    checkpoint=Path(args.checkpoint).resolve(strict=True)
    name='minigpt-validation-'+uuid.uuid4().hex[:8]
    environment={**os.environ,'MINIGPT_API_KEYS':secrets.token_hex(24)}
    command=['docker','run','--detach','--rm','--name',name,'--publish','127.0.0.1::8000',
        '--mount',f'type=bind,source={checkpoint},target=/artifacts/model.pt,readonly',
        '-e','MINIGPT_API_KEYS','-e','MINIGPT_CHECKPOINT=/artifacts/model.pt',
        '-e','MINIGPT_TOKENIZER=/app/tokenizer/tokenizer.json',
        '-e','MINIGPT_MODEL_CONFIG=/app/configs/medium.yaml','-e','OMP_NUM_THREADS=4',args.image]
    subprocess.run(command,env=environment,check=True,capture_output=True,text=True)
    report=dict(image=args.image,checkpoint=str(checkpoint),checks={},success=False)
    try:
        port=subprocess.check_output(['docker','port',name,'8000/tcp'],text=True).strip().split(':')[-1]
        with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=30) as client:
            for _ in range(120):
                try:
                    if client.get('/health/ready').status_code==200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError('container did not become ready')
            headers={'Authorization':'Bearer '+environment['MINIGPT_API_KEYS']}
            report['checks']['liveness']=client.get('/health/live').status_code==200
            report['checks']['readiness']=client.get('/health/ready').status_code==200
            report['checks']['authentication']=client.get('/v1/models').status_code==401
            models=client.get('/v1/models',headers=headers);models.raise_for_status()
            model=models.json()['data'][0]['id']
            result=client.post('/v1/completions',headers=headers,json=dict(model=model,prompt='Hello',max_tokens=8,temperature=0))
            result.raise_for_status()
            report['checks']['completion']=bool(result.json()['choices']) and result.json()['usage']['completion_tokens']>0
            metrics=client.get('/metrics',headers=headers)
            report['checks']['metrics']=metrics.status_code==200 and 'minigpt_output_tokens_total' in metrics.text
            report['checks']['non_root']=subprocess.check_output(['docker','exec',name,'id','-u'],text=True).strip()!='0'
            readonly=subprocess.check_output(['docker','inspect','--format','{{range .Mounts}}{{if eq .Destination "/artifacts/model.pt"}}{{.RW}}{{end}}{{end}}',name],text=True).strip()
            report['checks']['readonly_checkpoint']=readonly=='false'
            health=subprocess.run(['docker','exec',name,'python','-c',"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready',timeout=3)"],capture_output=True)
            report['checks']['docker_healthcheck_command']=health.returncode==0
            report['image_id']=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',args.image],text=True).strip()
            report['container_torch']=subprocess.check_output(['docker','exec',name,'python','-c','import torch; print(torch.__version__)'],text=True).strip()
            report['success']=all(report['checks'].values())
    finally:
        subprocess.run(['docker','stop','--time','10',name],capture_output=True)
        output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))
    if not report['success']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
