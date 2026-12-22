"""Create .venv, install every dependency and register the notebook kernel."""

import argparse
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TORCH_INDEX = "https://download.pytorch.org/whl/"


def main() -> int:
    """Run the installation steps and print how to start."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", nargs="?", const="cu132", metavar="CUDA_TAG",
        help="install the NVIDIA GPU build of PyTorch (needed on Windows; default tag: cu132)",
    )
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        print("Error: Python 3.12 or later is needed", file=sys.stderr)
        return 1

    folder = ROOT / ".venv"
    python = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not python.exists():
        print(f"Creating {folder}")
        venv.create(folder, with_pip=True)

    def run(*arguments: str) -> None:
        """Run the environment's Python from the repository root."""
        subprocess.check_call([str(python), "-m", *arguments], cwd=ROOT)

    try:
        run("pip", "install", "--upgrade", "pip")
        if args.gpu:
            run("pip", "uninstall", "-y", "torch")  # a CPU build would count as installed
            run("pip", "install", "torch==2.16.0", "--index-url", TORCH_INDEX + args.gpu)
        run("pip", "install", "-r", "requirements-notebook.txt")
        run("ipykernel", "install", "--user", "--name", "project11",
            "--display-name", "Python (project11)")
        subprocess.check_call(
            [str(python), "-c",
             "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available())"]
        )
    except subprocess.CalledProcessError as error:
        print(f"Error: a step failed (exit code {error.returncode}); see above", file=sys.stderr)
        return 1

    relative = python.relative_to(ROOT)
    print(f"\nDone. From the project folder, start the notebook with:\n  {relative} -m jupyter lab")
    return 0


if __name__ == "__main__":
    sys.exit(main())
