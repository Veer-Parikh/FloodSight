"""Build and run the complete offline CPU verification suite with Docker Compose."""

from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    compose = ["docker", "compose"]
    subprocess.run([*compose, "--profile", "*", "config", "--quiet"], cwd=root, check=True)
    for service in ("smoke", "tests", "phase1-tests", "phase2", "contextual"):
        subprocess.run([*compose, "run", "--build", "--rm", "-T", service], cwd=root, check=True)


if __name__ == "__main__":
    main()
