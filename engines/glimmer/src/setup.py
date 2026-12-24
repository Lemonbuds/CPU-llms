#!/usr/bin/env python3
"""From a copy of this repository to a conversation with Muse Glimmer 1.5, in one command, on Linux or on a Mac with an Apple processor.

  python3 setup.py DIR [--context 131072] [--threads N] [--look] [--no-chat]

DIR gets everything that is not in the repository, 16 GB in all: numpy and tokenizers in a Python environment of their own, the engine built for this
processor, and the model, which is read from Hugging Face (17 GB) and written in the engine's format. The model is Meta's own 4-bit version with its
drafter, not rounded any further. The computer needs 24 GB of memory for that, and a C++ compiler.

If it is interrupted, the same command goes on where it stopped. When everything is there it opens the conversation at once. --look only tells what it
found and what it would do. --threads: 2 to 31; without it, one for every fast core.
"""
import argparse, glob, hashlib, json, os, platform, re, shutil, ssl, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_GB, ENGINE_GB, MEMORY_GB = 15.5, 16, 20                                         # on the disk; in memory with a full context; what a computer must have
KNOWN = ssl.get_default_verify_paths()
NEEDS = ("numpy", "tokenizers") + (() if KNOWN.cafile or KNOWN.capath else ("certifi",))      # checkpoint.py takes the authorities for https from there if this Python knows none
AGAIN = "GLIMMER_SETUP_AGAIN"                                                       # this program has started itself with the Python in DIR


def ask(*command):
    """What a program prints, or nothing if it fails."""
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def fail(*words):
    sys.exit(" ".join(map(str, words)))


def cpus_of(path):
    """The processors in a list like 0-3,8."""
    parts = [p.split("-") for p in open(path).read().strip().split(",")]
    return {c for p in parts for c in range(int(p[0]), int(p[-1]) + 1)}


class Computer:
    def __init__(self):
        self.mac = sys.platform == "darwin"
        if self.mac:
            self.look_at_mac()
        elif sys.platform.startswith("linux"):
            self.look_at_linux()
        else:
            fail("Linux or macOS is needed. On Windows this runs in WSL.")

    def look_at_mac(self):
        number = lambda name: int(ask("sysctl", "-n", name) or 0)
        self.name, self.cores, self.memory = ask("sysctl", "-n", "machdep.cpu.brand_string"), number("hw.perflevel0.physicalcpu"), number("hw.memsize")
        if not number("hw.optional.arm64"):
            fail("Only Macs with an Apple processor have been tried, and this one has", self.name)
        if platform.machine() != "arm64":
            fail("This Python was made for Intel processors. Please run setup.py with one for Apple processors, such as /usr/bin/python3.")
        self.compiler, self.flags = os.environ.get("CXX", "clang++"), ["-std=c++20", "-mcpu=apple-m1"]
        self.advice = "xcode-select --install"

    def look_at_linux(self):
        info = open("/proc/cpuinfo").read()
        found = re.search(r"^model name\s*:\s*(.*)$", info, re.M)
        self.name = found[1] if found else platform.machine()
        flags = set(re.search(r"^(?:flags|Features)\s*:\s*(.*)$", info, re.M)[1].split())
        allowed = os.sched_getaffinity(0)
        if os.path.exists("/sys/devices/cpu_core/cpus"):                          # a processor with fast and slow cores
            allowed = allowed & cpus_of("/sys/devices/cpu_core/cpus") or allowed
        place = lambda c, what: open(f"/sys/devices/system/cpu/cpu{c}/topology/{what}").read().strip()
        try:
            self.cores = len({(place(c, "physical_package_id"), place(c, "core_id")) for c in allowed})
        except OSError:
            self.cores = len(allowed)
        self.memory = int(re.search(r"MemTotal:\s*(\d+)", open("/proc/meminfo").read())[1]) * 1024
        if platform.machine() == "aarch64":
            if "asimddp" not in flags:
                fail("This processor has no dot products of bytes (asimddp), which the engine needs.")
            native = "native"
        elif {"avx2", "fma", "bmi2"} <= flags:
            native = "native" if "avx512_vnni" in flags or "avx512f" not in flags else "haswell"
        else:
            fail("This processor has no AVX2, which the engine needs.")
        self.compiler, self.flags = os.environ.get("CXX", "g++"), ["-std=c++17", "-march=" + native]
        self.advice = "sudo apt install g++        (or the same for your system)"

    def unused(self):
        """Bytes of memory that no program holds now."""
        if self.mac:
            words = ask("vm_stat")
            pages = [int(re.search(rf"^Pages {kind}:\s*(\d+)", words, re.M)[1]) for kind in ("free", "inactive", "speculative")]
            return sum(pages) * int(re.search(r"page size of (\d+)", words)[1])
        return int(re.search(r"MemAvailable:\s*(\d+)", open("/proc/meminfo").read())[1]) * 1024

    def threads(self, wanted):
        """Threads that the work is divided among, and further ones that help them where the engine lets them."""
        all_ = min(max(wanted or self.cores, 2), 31)
        parts = max(t for t in (2, 4, 8, 16) if t <= all_)
        return parts, all_ - parts


class Setup:
    def __init__(self, a):
        self.a, self.computer, self.dir = a, Computer(), os.path.abspath(a.dir)
        self.threads, self.helpers = self.computer.threads(a.threads)
        self.model, self.tokenizer = os.path.join(self.dir, "model"), os.path.join(self.dir, "tokenizer.json")

    def look(self):
        c = self.computer
        at = self.dir
        while not os.path.exists(at):
            at = os.path.dirname(at)
        free, there = shutil.disk_usage(at).free / 1e9, os.path.exists(os.path.join(self.model, "index.txt"))
        have = sum(os.path.getsize(f) for f in glob.glob(os.path.join(self.model, "*"))) / 1e9
        print(f"This computer: {c.name}, {c.cores} fast cores, {c.memory / 1e9:.0f} GB of memory, {c.unused() / 1e9:.0f} of them unused now. {free:.0f} GB are free on the disk of {self.dir}")
        print(f"The engine will run with {self.threads + self.helpers} threads, built by {c.compiler} {' '.join(c.flags)}.", "The model is there." if there else f"{max(0, MODEL_GB - have):.0f} GB of the model are still missing.")
        if c.memory / 1e9 < MEMORY_GB and not self.a.layers:
            fail("The 4-bit weights need a computer with 24 GB of memory. With less, a part of them would be read from the disk for every word.")
        if not there and free < MODEL_GB - have + 1 and not self.a.layers:
            fail(f"{MODEL_GB - have + 1:.0f} GB of free disk are needed.")
        if not ask(c.compiler, "--version"):
            fail("There is no C++ compiler. This installs one:", c.advice)

    def python(self):
        """This Python if it has what is needed, or one in DIR that gets it. Nothing outside DIR changes."""
        if all(ask(sys.executable, "-c", f"import {n}; print(1)") for n in NEEDS):
            return
        own = os.path.join(self.dir, "python", "bin", "python3")
        if not ask(own, "-c", "import %s; print(1)" % ", ".join(NEEDS)):
            print("Installing", " and ".join(NEEDS), "in", os.path.join(self.dir, "python"), flush=True)
            if subprocess.run([sys.executable, "-m", "venv", os.path.join(self.dir, "python")]).returncode or subprocess.run([own, "-m", "pip", "install", "-q", *NEEDS]).returncode:
                fail("That did not work. Please install", " and ".join(NEEDS), "for", sys.executable, "and try again.")
        os.environ[AGAIN] = "yes"
        os.execv(own, [own, os.path.abspath(__file__), *sys.argv[1:]])

    def build(self):
        """The two libraries and a test of the kernels, again only if a source, the compiler or the number of threads has changed."""
        c, sources = self.computer, sorted(f for kind in ("*.h", "*.cpp", "*.inc") for f in glob.glob(os.path.join(HERE, kind)))
        command = [c.compiler, "-O3", *c.flags, f"-DTHREADS={self.threads}", f"-DEXTRA={self.helpers}"]
        state = hashlib.sha256("\n".join(command + [ask(c.compiler, "--version")]).encode() + b"".join(open(f, "rb").read() for f in sources)).hexdigest()
        note = os.path.join(self.dir, "built.txt")
        if os.path.exists(note) and open(note).read() == state:
            return
        print("Building the engine for this processor, and testing its kernels: a few minutes", flush=True)
        library = ["-shared", "-fPIC", "-pthread"]
        jobs = [("engine.cpp", "libglimmer.so", library), ("convert.cpp", "libconvert.so", library), ("test_kernels.cpp", "test_kernels", ["-pthread"])]
        running = [(name, subprocess.Popen([*command, os.path.join(HERE, source), "-o", os.path.join(self.dir, name), *more], stderr=subprocess.PIPE, text=True)) for source, name, more in jobs]
        for name, p in running:
            words = p.communicate()[1]
            if p.returncode:
                fail(f"{name} could not be built:\n", words[-3000:])
        test = subprocess.run([os.path.join(self.dir, "test_kernels")], capture_output=True, text=True)
        print(test.stdout.strip()[-400:])
        if test.returncode:
            fail("The kernels do not give the right numbers on this processor. That is an error in the engine: please report it.")
        with open(note, "w") as f:
            f.write(state)

    def fetch(self):
        if not os.path.exists(os.path.join(self.model, "index.txt")):
            print("Fetching the model. This can be interrupted: the same command goes on from there.", flush=True)
            done = subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--lib", os.path.join(self.dir, "libconvert.so"), "--out", self.model,
                                   "--plain", "--drafter-bits", "4", "--threads", str(self.threads), *(["--layers", str(self.a.layers)] if self.a.layers else [])])
            if done.returncode:
                sys.exit(done.returncode)
        if not os.path.exists(self.tokenizer):
            from checkpoint import TARGET, get
            with open(self.tokenizer + ".new", "wb") as f:
                f.write(get(TARGET, "main", "tokenizer.json"))
            os.replace(self.tokenizer + ".new", self.tokenizer)

    def run(self):
        if AGAIN not in os.environ:
            self.look()
        if self.a.look:
            return
        os.makedirs(self.dir, exist_ok=True)
        self.python()
        self.build()
        self.fetch()
        chat = [sys.executable, os.path.join(HERE, "chat.py"), "--lib", os.path.join(self.dir, "libglimmer.so"), "--weights", self.model, "--tokenizer", self.tokenizer, "--context", str(self.a.context)]
        if self.a.no_chat:
            print("Everything is there. This opens a conversation:\n" + " ".join(chat))
        else:
            if self.computer.unused() / 1e9 < ENGINE_GB:
                print(f"Other programs hold much of the memory. The engine takes up to {ENGINE_GB} GB, so it will be slow unless some of them are closed.", flush=True)
            os.execv(chat[0], chat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir")
    parser.add_argument("--context", type=int, default=131072, help="tokens that a conversation can have; they take their memory, 1 GB for 131072, only as they come")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--look", action="store_true")
    parser.add_argument("--no-chat", action="store_true")
    parser.add_argument("--layers", type=int, help=argparse.SUPPRESS)              # a part of the model, to test this program
    Setup(parser.parse_args()).run()
