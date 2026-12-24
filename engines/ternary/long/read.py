"""Reads prefix.npy (build.py) into the context, reports the speed on the way and saves the context.

usage: python read.py inkling|bonsai MODEL_DIRECTORY LIBRARY DOCUMENT_DIRECTORY CONTEXT_TOKENS [NAME]    (writes DOCUMENT_DIRECTORY/NAME.bin, "context" by default)"""
import json, os, resource, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

which, model, library, where, room = sys.argv[1:6]; name = sys.argv[6] if len(sys.argv) > 6 else "context"; p = np.load(f"{where}/prefix.npy").astype(np.int32); m = engines.load(which, model, library, int(room)); size = m.most
memory = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << 20 if sys.platform == "darwin" else 1024); start = last = time.time(); m.spent()
for i in range(0, len(p), size):
    done = min(i + size, len(p)); m.step(p[i:i + size], 0, later=len(p) - done)
    if done % 8192 == 0 or done == len(p):
        s = m.spent(); now = time.time(); print(json.dumps(dict(tokens=done, seconds=round(now - start, 1), rate=round((done - (done - 1) // 8192 * 8192) / (now - last), 1), memory_mb=memory(), **{k: round(x, 1) for k, x in zip(m.PARTS, s) if x >= .05 * (now - last)})), flush=True); last = now
m.save(f"{where}/{name}.bin"); print("saved", os.path.getsize(f"{where}/{name}.bin") // 1000000, "MB", flush=True); os._exit(0)
