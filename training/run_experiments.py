"""Run YAML-configured experiments and automatically log optional benchmarks."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


def run_manifest(path):
    manifest = yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    runs = manifest.get('experiments', [])
    if not runs:
        raise ValueError('manifest must contain experiments')
    for run in runs:
        name = run['name']
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError('experiment name must be one path component')
        stage = run.get('stage', 'pretrain')
        if stage not in ('pretrain', 'sft'):
            raise ValueError('stage must be pretrain or sft')
        output = Path(manifest.get('output_dir', 'experiments/configured')) / name
        if (output/'run.json').exists():
            raise ValueError(f'completed experiment already exists: {output}')
        output.mkdir(parents=True, exist_ok=True)
        arguments = run.get('arguments', [])
        if not isinstance(arguments, list):
            raise ValueError('arguments must be a YAML list of CLI arguments')
        command = [sys.executable, '-m', f'training.{stage}', *map(str, arguments), '--output-dir', str(output)]
        record = dict(name=name, command=command, benchmark_status='not_requested')
        (output/'experiment.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf8')
        with (output/'training.log').open('w', encoding='utf8') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        benchmark = run.get('benchmark')
        if benchmark:
            module = benchmark['module']
            if module not in ('evaluation.benchmark_suite', 'evaluation.profile_runtime'):
                raise ValueError('unsupported benchmark module')
            command = [sys.executable, '-m', module, *map(str, benchmark.get('arguments', []))]
            record['benchmark_command'] = command
            with (output/'benchmark.log').open('w', encoding='utf8') as log:
                try:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError:
                    record['benchmark_status'] = 'failed'
                    (output/'experiment.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf8')
                    raise
            record['benchmark_status'] = 'complete'
        (output/'experiment.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest')
    run_manifest(parser.parse_args().manifest)
