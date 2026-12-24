"""Qwen 3.8 27B ready to talk on this computer, Linux or macOS, in one go: builds the engine for its processor, fetches the model (5.9 GB, turned into the engine's
form on the way, 6.5 GB on the disk) and its tokenizer, and has it say something.

usage: python setup.py DIRECTORY [--model FILE_OR_ADDRESS] [--threads N]

DIRECTORY: where all of this goes; what is there already is not fetched again. model: Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf, if it is on the disk. threads: one
for every core by default, on a Mac for every fast one. Needs 8 GB of free memory, 12.4 for a context of 128K."""
import argparse, os, platform, shutil, subprocess, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); BONSAI = os.path.join(HERE, "bonsai")
MODEL = "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"; TOKENIZER = "https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/tokenizer.json"


def cores():
    """How many threads: they are not faster for two on a core."""
    if sys.platform == "darwin": return int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True).stdout or os.cpu_count())
    own = set()
    for c in os.sched_getaffinity(0):
        try: own.add(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read())
        except OSError: own.add(c)
    return len(own)


def build(source, to, threads, *more):
    mac = sys.platform == "darwin"; compiler = next((x for x in (("clang++",) if mac else ("g++", "clang++")) if shutil.which(x)), None)
    if not compiler: sys.exit("There is no C++ compiler. " + ("Install it with: xcode-select --install" if mac else "Install g++ 13 or later."))
    arm = platform.machine() in ("arm64", "aarch64"); flags = ["-O3", "-pthread", "-shared", "-fPIC", f"-DTHREADS={threads}", "-w"] + (["-std=c++20", "-mcpu=apple-m1" if mac else "-mcpu=native"] if arm else ["-std=c++17", "-march=native"]) + ([] if mac else list(more))
    print(f"building {os.path.basename(to)} with {compiler}", flush=True); subprocess.run([compiler, *flags, "-o", to, os.path.join(BONSAI, source)], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("directory"); p.add_argument("--model", default=MODEL); p.add_argument("--threads", type=int, default=cores()); a = p.parse_args()
    try: import numpy, tokenizers
    except ImportError as e: sys.exit(f"{e}. Install both with: {sys.executable} -m pip install numpy tokenizers")
    to = os.path.abspath(a.directory); os.makedirs(to, exist_ok=True); there = lambda *names: all(os.path.exists(os.path.join(to, x)) for x in names); python = lambda *what: subprocess.run([sys.executable, *what], check=True)
    build("bonsai.cpp", os.path.join(to, "bonsai.so"), a.threads)
    if not there("small.txt", "frequent.bin"):
        if shutil.disk_usage(to).free < 6.6e9: sys.exit("The disk needs 6.6 GB of free space.")
        build("convert.cpp", os.path.join(BONSAI, "convert.so"), a.threads, "-fopenmp"); print("fetching and converting the model, some minutes", flush=True)
        python("-I", os.path.join(BONSAI, "convert.py"), a.model, to); python("-I", os.path.join(BONSAI, "convert_next.py"), a.model, to, os.path.join(BONSAI, "frequent.txt"))
    if not there("tokenizer.json"): urllib.request.urlretrieve(TOKENIZER, os.path.join(to, "tokenizer.part")); os.rename(os.path.join(to, "tokenizer.part"), os.path.join(to, "tokenizer.json"))
    chat = os.path.join(HERE, "chat.py"); subprocess.run([sys.executable, chat, "bonsai", to, "--context", "4096"], input="Say hello in one sentence and name one thing that you can do.\n\n\n", text=True, check=True)
    print(f"\n\nA conversation: {sys.executable} {chat} bonsai {to}")
