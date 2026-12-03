"""Run the kernel workload under installed NVIDIA Nsight CLI tooling."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool',choices=['nsys','ncu'],default='nsys')
    parser.add_argument('--executable',help='Explicit path when the profiler is not on PATH')
    parser.add_argument('--output-dir',default='experiments/nvidia_profile')
    args=parser.parse_args()
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    executable=args.executable or shutil.which(args.tool)
    summary=Path('evaluation/results/cuda_kernels/nvidia_profile.json')
    summary.parent.mkdir(parents=True,exist_ok=True)
    if not executable:
        summary.write_text(json.dumps(dict(tool=args.tool,status='not_installed',
            note='No Nsight capture was performed. CUDA-event benchmarks and PyTorch/CUPTI profiles are separate evidence.'),indent=2)+'\n',encoding='utf8')
        print(f'{args.tool} not installed or not on PATH; install NVIDIA Nsight and rerun with --executable if needed.')
        raise SystemExit(2)
    workload=[sys.executable,'-m','evaluation.benchmark_cuda_kernels','--profile-only']
    if args.tool=='nsys':
        command=[executable,'profile','--trace=cuda,nvtx','--force-overwrite=true','--output',str(output/'kernels'),*workload]
    else:
        command=[executable,'--set','basic','--launch-count','20','--force-overwrite','--export',str(output/'kernels'),*workload]
    result=subprocess.run(command,check=False)
    summary.write_text(json.dumps(dict(tool=args.tool,status='captured' if result.returncode==0 else 'failed',
        returncode=result.returncode,command=command,artifact_directory=str(output)),indent=2)+'\n',encoding='utf8')
    raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
