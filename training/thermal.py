"""Opt-in fail-closed GPU telemetry and conservative training duty cycling."""
import json
import subprocess
import time
from pathlib import Path


class ThermalGuard:
    def __init__(self, *, pause_c=62, resume_c=52, stop_c=72, poll_seconds=2.,
                 batch_delay_seconds=.1, max_cooldown_seconds=300., log_path='experiments/thermal.jsonl', gpu_index=0):
        if not 0 < resume_c < pause_c < stop_c or poll_seconds <= 0 or batch_delay_seconds < 0:
            raise ValueError('invalid thermal limits')
        self.pause_c,self.resume_c,self.stop_c=pause_c,resume_c,stop_c
        self.poll_seconds,self.delay=poll_seconds,batch_delay_seconds
        self.max_cooldown=max_cooldown_seconds
        self.path=Path(log_path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.gpu_index=gpu_index
        self.last_poll=-float('inf')

    def read(self):
        result=subprocess.run(['nvidia-smi',f'--id={self.gpu_index}',
            '--query-gpu=temperature.gpu,utilization.gpu,memory.used','--format=csv,noheader,nounits'],
            check=True,capture_output=True,text=True,timeout=5)
        temperature,utilization,memory=map(float,result.stdout.strip().split(','))
        record=dict(monotonic_seconds=time.monotonic(),temperature_c=temperature,
                    gpu_utilization_percent=utilization,memory_mib=memory)
        with self.path.open('a',encoding='utf8') as stream:stream.write(json.dumps(record)+'\n')
        self.last_poll=time.monotonic()
        return temperature

    def check(self):
        time.sleep(self.delay)
        if time.monotonic()-self.last_poll < self.poll_seconds:return
        temperature=self.read()  # Telemetry errors stop the run instead of disabling checks.
        if temperature >= self.stop_c:
            raise RuntimeError(f'GPU reached stop temperature {temperature} C; training stopped')
        if temperature < self.pause_c:return
        print(f'GPU {temperature} C: cooling until <= {self.resume_c} C',flush=True)
        start=time.monotonic()
        while temperature > self.resume_c:
            if time.monotonic()-start > self.max_cooldown:
                raise RuntimeError('GPU cooldown timed out; training stopped')
            time.sleep(self.poll_seconds)
            temperature=self.read()
            if temperature >= self.stop_c:
                raise RuntimeError('GPU stop temperature reached during cooldown')
