"""Set up AMLSim on Apple Silicon macOS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
AMLSIM = ROOT / "vendor/AMLSim"
COMMIT_ID = "7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Check installed runtime without downloading or building")
    args = parser.parse_args()

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This setup script requires Apple Silicon macOS.")

    if not (AMLSIM / ".git").exists():
        parser.error("Clone AMLSim into vendor/AMLSim as shown in README.md.")

    revision = subprocess.check_output(["git", "-C", str(AMLSIM), "rev-parse", "HEAD"], text=True).strip()

    if revision != COMMIT_ID:
        parser.error(f"Check out AMLSim commit {COMMIT_ID} before running setup.")

    records = json.loads(Path(__file__).with_name("runtime_downloads.json").read_text())

    for record in records:
        path = ROOT / record["file"]

        if not path.exists():
            if args.check:
                raise FileNotFoundError(path)

            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(record["url"], path)

        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Downloaded checksum mismatch: {path}")

    tools = ROOT / ".tools"

    if not args.check:
        if not list((tools / "java").glob("*/Contents/Home/bin/java")):
            with tarfile.open(tools / "downloads/jdk8.tar.gz") as archive:
                archive.extractall(tools / "java", filter="data")

        if not (tools / "mason/mason-20").exists():
            with tarfile.open(tools / "downloads/mason-v20.tar.gz") as archive:
                archive.extractall(tools / "mason", filter="data")

        for jar in (tools / "downloads").glob("*.jar"):
            shutil.copy2(jar, AMLSIM / "jars" / jar.name)

        env = dict(os.environ, UV_CACHE_DIR=str(ROOT / ".cache/uv"),
                   UV_PYTHON_BIN_DIR=str(tools / "bin"))
        python = tools / "python/cpython-3.8.20-macos-aarch64-none/bin/python3.8"

        if not python.exists():
            subprocess.run(["uv", "python", "install", "3.8.20", "--install-dir", str(tools / "python")], env=env, check=True)

        if not (ROOT / ".sim-venv/bin/python").exists():
            subprocess.run(["uv", "venv", str(ROOT / ".sim-venv"), "--python", str(python)], env=env, check=True)

        subprocess.run(["uv", "pip", "install", "--python", str(ROOT / ".sim-venv/bin/python"),
                        "-r", str(ROOT / "requirements-simulator.txt")], env=env, check=True)
        java_home = next((tools / "java").glob("*/Contents/Home"))
        destination = AMLSIM / "target/classes"
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(java_home / "bin/javac"), "-encoding", "UTF-8", "-cp", str(AMLSIM / "jars/*"),
                        "-sourcepath", os.pathsep.join([str(AMLSIM / "src/main/java"), str(tools / "mason/mason-20/mason/src/main/java")]),
                        "-d", str(destination), *map(str, sorted((AMLSIM / "src/main/java").rglob("*.java")))], check=True)

    java = next((tools / "java").glob("*/Contents/Home/bin/java"))
    subprocess.run([str(java), "-version"], check=True)
    subprocess.run([str(ROOT / ".sim-venv/bin/python"), "-c",
                    "import networkx,numpy; assert networkx.__version__=='1.11'; assert numpy.__version__=='1.24.4'; print('Simulator Python packages verified')"], check=True)

    if not (AMLSIM / "target/classes/amlsim/AMLSim.class").exists():
        raise FileNotFoundError("Simulator has not been compiled")

    print("AMLSim setup checked.")


if __name__ == "__main__":
    main()
