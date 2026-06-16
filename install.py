"""Install dependencies for DQN-Atari with configurable PyTorch backend.

Usage:
  python install.py --xpu    # Intel GPU (Meteor Lake, Arc, etc.)
  python install.py --cuda   # NVIDIA GPU
  python install.py --cpu    # CPU only

The script assumes a conda environment is already active.
"""

import argparse
import subprocess
import sys
from pathlib import Path

TORCH_XPU_VERSION = "2.10.0"
TORCH_XPU_INDEX = "https://download.pytorch.org/whl/xpu"
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"
REQUIREMENTS = Path(__file__).parent / "requirements.txt"


def run(cmd: list[str]) -> None:
    print(f"  \033[36m{' '.join(cmd)}\033[0m")
    subprocess.check_call(cmd)


def install_torch(variant: str) -> None:
    if variant == "xpu":
        run([sys.executable, "-m", "pip", "install",
             f"torch=={TORCH_XPU_VERSION}",
             "--index-url", TORCH_XPU_INDEX])
    elif variant == "cuda":
        run([sys.executable, "-m", "pip", "install",
             "torch", "torchvision", "torchaudio",
             "--index-url", TORCH_CUDA_INDEX])
    elif variant == "cpu":
        run([sys.executable, "-m", "pip", "install",
             "torch", "torchvision", "torchaudio",
             "--index-url", "https://download.pytorch.org/whl/cpu"])
    else:
        raise ValueError(f"Unknown variant: {variant}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Install DQN-Atari dependencies")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--xpu", action="store_true", help="Intel GPU (Meteor Lake, Arc)")
    group.add_argument("--cuda", action="store_true", help="NVIDIA GPU")
    group.add_argument("--cpu", action="store_true", help="CPU only")
    args = parser.parse_args()

    variant = "xpu" if args.xpu else "cuda" if args.cuda else "cpu"
    print(f"\n=== Installing PyTorch ({variant}) ===")
    install_torch(variant)

    print(f"\n=== Installing other dependencies ===")
    run([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)])

    print("\n=== Done ===")
    print(f"Run   python -c \"import torch; print(torch.__version__)\"   to verify.")


if __name__ == "__main__":
    main()
