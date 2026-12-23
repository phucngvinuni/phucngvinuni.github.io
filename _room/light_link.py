"""Exports the trained encoder and decoder of https://github.com/phucngvinuni/DAC-JSCC for the browser.
Batch normalisation is folded into the convolutions and the weights are stored as 8-bit numbers.
Run from the repository root: python3 _room/light_link.py path/to/DAC-JSCC"""

import base64, collections, csv, io, json, pickle, sys, zipfile
import numpy as np

R = sys.argv[1].rstrip("/") + "/"


class U(pickle.Unpickler):
    def persistent_load(self, pid):
        return (getattr(pid[1], "__name__", str(pid[1])), pid[2])

    def find_class(self, m, n):
        if n == "OrderedDict":
            return collections.OrderedDict
        if n == "_rebuild_tensor_v2":
            return lambda st, off, size, stride, *a: (st, off, size, stride)
        return type(n, (), {})


def load(f):
    z = zipfile.ZipFile(R + f)
    root = z.namelist()[0].split("/")[0]
    d = U(io.BytesIO(z.read(root + "/data.pkl"))).load()
    out = {}
    for k, (st, off, size, stride) in d.items():
        t = np.frombuffer(z.read(f"{root}/data/{st[1]}"), dtype=np.int64 if "Long" in st[0] else np.float32)
        n = int(np.prod(size)) if size else 1
        a = t[off : off + n].reshape(size)
        if len(size) > 1:
            c = [int(np.prod(size[i + 1 :])) for i in range(len(size))]
            assert tuple(stride) == tuple(c), (k, stride, c)
        out[k] = a.astype(np.float64)
    return out


E = load("linear_mnist_enc.pth")
D = load("linear_mnist_dec.pth")


def fold(w, b, g, be, mu, var, axis):
    s = g / np.sqrt(var + 1e-5)
    sh = [1] * 4
    sh[axis] = -1
    return w * s.reshape(sh), (b - mu) * s + be


c1 = fold(E["net.0.weight"], E["net.0.bias"], E["net.1.weight"], E["net.1.bias"], E["net.1.running_mean"], E["net.1.running_var"], 0)
c2 = fold(E["net.3.weight"], E["net.3.bias"], E["net.4.weight"], E["net.4.bias"], E["net.4.running_mean"], E["net.4.running_var"], 0)
f1 = (E["net.7.weight"], E["net.7.bias"])
f2 = (D["linear.weight"], D["linear.bias"])
t1 = fold(D["net.2.weight"], D["net.2.bias"], D["net.3.weight"], D["net.3.bias"], D["net.3.running_mean"], D["net.3.running_var"], 1)
t2 = (D["net.5.weight"], D["net.5.bias"])
P = dict(c1=c1, c2=c2, f1=f1, f2=f2, t1=t1, t2=t2)
if __name__ == "__main__":
    m = json.load(open(R + "good_dac_map.json"))
    dac = np.array(m["dac_indices"])
    sen = np.array(m["sensor_values"])
    by = collections.defaultdict(list)
    for a, b in list(csv.reader(open(R + "final_merged_dataset.csv")))[1:]:
        by[int(a)].append(int(b))
    rng = np.random.default_rng(1)
    text = lambda a: base64.b64encode(a.tobytes()).decode()
    out = {"layers": {}}
    for k, (w, b) in P.items():
        ax = 1 if k in ("t1", "t2") else 0
        s = np.abs(w).max(axis=tuple(i for i in range(w.ndim) if i != ax), keepdims=True) / 127
        out["layers"][k] = {
            "shape": list(w.shape),
            "scale": text(s.ravel().astype("<f4")),
            "bias": text(b.astype("<f4")),
            "weight": text(np.round(w / s).astype(np.int8)),
        }
    out["dac"] = [int(v) for v in dac]
    out["low"] = float(sen.min())
    out["high"] = float(sen.max())
    out["readings"] = [[int(v) for v in rng.choice(by[d], 40)] for d in dac]
    json.dump(out, open("assets/data/light-link.json", "w"), separators=(",", ":"))
