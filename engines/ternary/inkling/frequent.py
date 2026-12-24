"""The words from which a drafter guesses: the 40,960 that are most frequent in samples of English stories, code, articles and replies.

usage: python -I frequent.py TOKENIZER.json OUT.txt WORDS SPECIAL WEIGHT:FILE [WEIGHT:FILE ...]
WORDS: the size of the model's vocabulary, a multiple of 64. SPECIAL: from:to, tokens that must be in the list. The files are texts; the shares of the words in
each are added up with the weights. For Inkling 2 Mini: 200064 200000:200058, for Bonsai 248320 248044:248077

Writes one bit for each word, compressed, as text. The converters of the drafters make the engines' lists from it. Which words are in it changes only the speed,
never the text that the model writes: a word outside of the list is simply not guessed before the text has had it once."""
import base64, os, sys, textwrap, zlib
import numpy as np
ROWS, HERE = 40960, os.path.dirname(os.path.abspath(__file__))


def read(path=os.path.join(HERE, "frequent.txt")):
    return np.flatnonzero(np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(open(path).read())), np.uint8))).astype(np.int32)


def write(words, path, total):
    bits = np.zeros(total, np.uint8); bits[words] = 1; assert bits.sum() == ROWS
    open(path, "w").write("\n".join(textwrap.wrap(base64.b64encode(zlib.compress(np.packbits(bits).tobytes(), 9)).decode(), 158)) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines
    words, total = engines.words(sys.argv[1]), int(sys.argv[3]); share = np.zeros(total)
    for a in sys.argv[5:]:
        weight, path = a.split(":", 1); text = open(path, errors="ignore").read(); count = np.zeros(total)
        for i in range(0, len(text), 1 << 20):
            for e in words.encode_batch([text[j:j + 20000] for j in range(i, min(i + (1 << 20), len(text)), 20000)]): count += np.bincount(np.asarray(e.ids, np.int64), minlength=total)
        share += float(weight) * count / count.sum()
    a, b = map(int, sys.argv[4].split(":")); share[a:b] = 2; write(np.argsort(-share, kind="stable")[:ROWS], sys.argv[2], total)
