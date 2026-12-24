"""Independent direct reduction, including the lagged writes, split windows and repeated exposure."""

import torch

from ..length.common import read
from .stream import Stream, verify


def cpu_check():
    gen = torch.Generator(device="cpu").manual_seed(510)
    n, lr, wd, a, b, eps = 11, 0.03, 0.01, 0.9, 0.98, 1e-8
    stream = Stream([("toy", n, lr, wd, a, b, eps)], block=5)
    raw, corr = torch.randn(2, 100, n, generator=gen, device="cpu")
    raw[:, 0] = corr[:, 0] = 0
    r, c = (-0.72 * raw).double(), (-0.37 * (raw + corr)).double()
    master = torch.zeros_like(raw[0])
    k = torch.arange(1, 101, dtype=torch.double, device="cpu")
    lag = k[:, None] - k

    def weights(beta):
        return torch.where(lag >= 0, (1 - beta) * beta**lag / (1 - beta ** k[:, None]), 0.0)

    A, H = weights(a), weights(b)
    M, V = A @ r, H @ r.square()
    p = 1 / (V.sqrt() + eps)
    xe = (A @ c) / ((H @ c.square()).sqrt() + eps)
    xt = (A.tril(-1) @ r + A.diag()[:, None] * c) / (
        (H.tril(-1) @ r.square() + H.diag()[:, None] * c.square()).sqrt() + eps
    )
    A, H = A.tril(-1), H.tril(-1)
    d, e = r - c, r.square() - c.square()
    D = A @ d

    def gap(mask):
        return p - 1 / ((V - H @ (mask * e)).sqrt() + eps)

    g = gap(1.0)
    early = (k <= 50)[:, None]
    de, dl = A @ (early * d), A @ ((~early) * d)
    den = (V.sqrt() + (V - H @ e).sqrt()) * (V.sqrt() + eps) * ((V - H @ e).sqrt() + eps)
    C = torch.where(den > 0, -1 / den, 0.0)
    direct = dict(
        xt=M * p - xt,
        xe=M * p - xe,
        m=D * p,
        B=M * g,
        I=D * g,
        diag=C * ((A * H) @ (d * e)),
        mE=de * p,
        mL=dl * p,
        BE=M * gap(early),
        BL=M * gap(~early),
        IEL=de * gap(~early),
        ILE=dl * gap(early),
    )
    cross = torch.einsum("ts,tr,sn,rn->tsrn", A, H, d, e)
    for name, mask in [("newM", lag > 0), ("newV", lag < 0)]:
        direct[name] = C * (cross * mask[None, :, :, None]).sum((1, 2))
    for i in range(100):
        info = stream.advance([(raw[i], corr[i], master)], dict(raw=0.72, sc=0.37))
        t = i + 1
        if t == 1:
            assert not any(stream.data[key].count_nonzero() for key in ("m", "B", "I"))
        if t in (50, 100):
            discount = lr * (1 - lr * wd) ** (t - k[:t, None])
            direct[f"repeat{t}"] = A[:t].sum(0)[:, None] * p * d
            for field, x in direct.items():
                if field.startswith("repeat") and field != f"repeat{t}":
                    continue
                torch.testing.assert_close(
                    stream.data[field].double(), (discount * x[:t]).sum(0), rtol=1e-5, atol=3e-7, msg=field
                )
        assert info["split_error"] < 1e-10 and info["rational_error"] < 1e-10
    return {"history_direct_steps": 100, "history_endpoints": [0, 50, 100]}


def check_run(root):
    folder = root / "history"
    for t in range(1, 101):
        row = read(folder / f"step-{t:04d}.json")
        if row["step"] != t or row != read(root / "length" / f"step-{t:04d}.json")["history"]:
            raise ValueError("History does not match the native trajectory")
    return [verify(folder, t) for t in (0, 50, 100)]
