"""Write tiny synthetic ITCH 5.0 files for testing the C++ parser."""
import gzip
import struct


def _hdr(t: bytes, locate: int, ts: int) -> bytes:
    return t + struct.pack(">HH", locate, 0) + ts.to_bytes(6, "big")


def sym8(s: str) -> bytes:
    return s.encode().ljust(8)


def R(locate, ts, sym, market=b"Q", issue=b"C", etp=b"N"):
    body = _hdr(b"R", locate, ts) + sym8(sym) + market + b"N" + struct.pack(">I", 100) + b"N" + issue
    body += b"Z " + b"P" + b" " + b"N" + b"1" + etp + struct.pack(">I", 0) + b"N"
    assert len(body) == 39, len(body)
    return body


def H(locate, ts, sym, state=b"T"):
    body = _hdr(b"H", locate, ts) + sym8(sym) + state + b" " + b"    "
    assert len(body) == 25
    return body


def A(locate, ts, ref, side, shares, sym, price):
    body = _hdr(b"A", locate, ts) + struct.pack(">Q", ref) + side + struct.pack(">I", shares) + sym8(sym)
    body += struct.pack(">I", price)
    assert len(body) == 36
    return body


def E(locate, ts, ref, shares):
    body = _hdr(b"E", locate, ts) + struct.pack(">QIQ", ref, shares, 1)
    assert len(body) == 31
    return body


def C(locate, ts, ref, shares, price):
    body = _hdr(b"C", locate, ts) + struct.pack(">QIQ", ref, shares, 2) + b"Y" + struct.pack(">I", price)
    assert len(body) == 36
    return body


def X(locate, ts, ref, shares):
    body = _hdr(b"X", locate, ts) + struct.pack(">QI", ref, shares)
    assert len(body) == 23
    return body


def D(locate, ts, ref):
    body = _hdr(b"D", locate, ts) + struct.pack(">Q", ref)
    assert len(body) == 19
    return body


def U(locate, ts, old, new, shares, price):
    body = _hdr(b"U", locate, ts) + struct.pack(">QQII", old, new, shares, price)
    assert len(body) == 35
    return body


def P(locate, ts, shares, sym, price):
    body = _hdr(b"P", locate, ts) + struct.pack(">Q", 0) + b"B" + struct.pack(">I", shares) + sym8(sym)
    body += struct.pack(">IQ", price, 9)
    assert len(body) == 44
    return body


def write(path, msgs):
    with gzip.open(path, "wb") as f:
        for m in msgs:
            f.write(struct.pack(">H", len(m)) + m)
