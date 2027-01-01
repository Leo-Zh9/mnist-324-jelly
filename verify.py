"""Run an entry (mnist323.jelly unless another is named) in the original Jelly interpreter on all 10,000 MNIST test images (about 4 CPU minutes).

git clone https://github.com/DennisMitchell/jellylanguage
git -C jellylanguage checkout 70c9fd93ab009c05dc396f8cc091f72b212fb188
pip install numpy==2.0.2 sympy==1.13.3
python verify.py jellylanguage [mnist324.jelly]
"""
import gzip, hashlib, os, sys, urllib.request, warnings
from multiprocessing import Pool

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "jellylanguage")
from jelly import interpreter

CODE = open(os.path.join(HERE, sys.argv[2] if len(sys.argv) > 2 else "mnist323.jelly"), "rb").read()
CHAIN = interpreter.parse_code("".join(interpreter.code_page[b] for b in CODE).replace("\u00b6", "\n"))[-1]


def get(name, skip):
    url = "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-" + name + "-ubyte.gz"
    return gzip.decompress(urllib.request.urlopen(url).read())[skip:]


def answer(x):
    v = interpreter.variadic_chain(CHAIN, [[list(x[r : r + 28]) for r in range(0, 784, 28)]])
    while isinstance(v, list):
        v = v[0] if len(v) == 1 else -1  # a tie is a wrong answer
    return int(v)


if __name__ == "__main__":
    x, y = get("images-idx3", 16), get("labels-idx1", 8)
    with Pool() as pool:
        out = pool.map(answer, [x[i : i + 784] for i in range(0, len(x), 784)], chunksize=50)
    print(len(CODE), "bytes, SHA-256", hashlib.sha256(CODE).hexdigest())
    print(sum(a == b for a, b in zip(out, y)), "of", len(y), "right,", sum(not 0 <= a <= 9 for a in out), "invalid")
