# small script for running different tests

import subprocess

SCRIPT = "resnet_benchmark.py"

def run(cmd):
    print(f"\nRunning: {cmd}\n")
    subprocess.run(cmd, shell=True, check=True)

def main():
    experiments = [
        # Baseline
        f"python {SCRIPT} --model resnet18 --epochs 2 --batch-size 32 --dataset-size 2048 --dataset-mode memory --num-workers 0",

        # Parallel loading
        f"python {SCRIPT} --model resnet18 --epochs 2 --batch-size 32 --dataset-size 2048 --dataset-mode memory --num-workers 4 --pin-memory --persistent-workers",

        # Slow I/O
        f"python {SCRIPT} --model resnet18 --epochs 2 --batch-size 32 --dataset-size 2048 --dataset-mode cpu_generate --io-delay-ms 5 --num-workers 4 --pin-memory --persistent-workers",

        # CPU preprocessing
        f"python {SCRIPT} --model resnet18 --epochs 2 --batch-size 32 --dataset-size 2048 --dataset-mode cpu_generate --extra-cpu-work 5 --num-workers 4 --pin-memory --persistent-workers",

        # Heavy model
        f"python {SCRIPT} --model resnet50 --epochs 2 --batch-size 32 --dataset-size 2048 --dataset-mode memory --num-workers 4 --pin-memory --persistent-workers",

        # Stress test
        f"python {SCRIPT} --model resnet18 --epochs 2 --batch-size 32 --dataset-size 2048 --dataset-mode cpu_generate --io-delay-ms 10 --extra-cpu-work 5 --num-workers 2",
    ]

    for cmd in experiments:
        run(cmd)

if __name__ == "__main__":
    main()