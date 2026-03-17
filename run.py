"""Bootstrap: create venv, install dependencies, launch the app."""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
VENV_DIR = PROJECT_ROOT / "venv"
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"

# Windows vs Unix python path
if sys.platform == "win32":
    VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe"
    VENV_PIP = VENV_DIR / "Scripts" / "pip.exe"
else:
    VENV_PYTHON = VENV_DIR / "bin" / "python"
    VENV_PIP = VENV_DIR / "bin" / "pip"


def ensure_venv():
    """Create virtual environment if it doesn't exist."""
    if VENV_PYTHON.exists():
        print("[OK] Virtual environment found.")
        return
    print("[...] Creating virtual environment...")
    subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])
    print("[OK] Virtual environment created.")


def install_deps():
    """Install requirements into the venv."""
    print("[...] Installing dependencies (this may take a few minutes)...")
    subprocess.check_call([
        str(VENV_PYTHON), "-m", "pip", "install", "--upgrade", "pip"
    ], stdout=subprocess.DEVNULL)
    subprocess.check_call([
        str(VENV_PYTHON), "-m", "pip", "install", "-r", str(REQUIREMENTS)
    ])
    print("[OK] Dependencies installed.")


def check_deps():
    """Quick check if key packages are importable."""
    result = subprocess.run(
        [str(VENV_PYTHON), "-c", "import gradio; import cv2; import sounddevice"],
        capture_output=True, text=True,
    )
    return result.returncode == 0


def launch_app():
    """Launch the Gradio app using the venv Python."""
    print("[...] Launching Speech Practice app...")
    print("      Open http://127.0.0.1:7860 in your browser")
    print()
    subprocess.call([str(VENV_PYTHON), str(PROJECT_ROOT / "app.py")])


def main():
    print("=" * 50)
    print("  Speech Practice — Setup & Launch")
    print("=" * 50)
    print()

    ensure_venv()

    if not check_deps():
        install_deps()
    else:
        print("[OK] Dependencies already installed.")

    # Create data directories
    (PROJECT_ROOT / "data" / "sessions").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "data" / "scripts").mkdir(parents=True, exist_ok=True)

    launch_app()


if __name__ == "__main__":
    main()
