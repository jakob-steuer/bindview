"""Trajectory frames with NumPy alone: a measurement of what readers of our own would cost. A SKETCH.

XTC and TRR (GROMACS), DCD (CHARMM, NAMD, OpenMM) and AMBER NetCDF in the classic (NetCDF-3) form. Every
reader indexes the file once (frame offsets; no coordinates are read for that), then hands out one frame at
a time as an (atoms, 3) float32 array in angstrom. Nothing is held between frames.

    r = open_trajectory("md.xtc")
    for xyz in r.frames(stride=10, atoms=indices): ...
    xyz = r.frame(3000)
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterator

import numpy as np

MAGICINTS = (0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203, 256, 322, 406,
             512, 645, 812, 1024, 1290, 1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192, 10321, 13003, 16384, 20642,
             26007, 32768, 41285, 52015, 65536, 82570, 104031, 131072, 165140, 208063, 262144, 330280, 416127,
             524287, 660561, 832255, 1048576, 1321122, 1664510, 2097152, 2642245, 3329021, 4194304, 5284491,
             6658042, 8388607, 10568983, 13316085, 16777216)
FIRSTIDX = 9


class Reader:
    n_atoms: int
    n_frames: int

    def frame(self, i: int) -> np.ndarray:
        raise NotImplementedError

    def frames(self, stride: int = 1, atoms: "np.ndarray | None" = None) -> Iterator[np.ndarray]:
        for i in range(0, self.n_frames, stride):
            x = self.frame(i)
            yield x if atoms is None else x[atoms]


# ------------------------------------------------------------------------------------------------- XTC
def _xtc_coords(data: bytes, n: int, minint: tuple, maxint: tuple, smallidx: int) -> np.ndarray:
    """The integers of one compressed frame (the algorithm of GROMACS' xdr3dfcoord, read side)."""
    size = [maxint[k] - minint[k] + 1 for k in range(3)]
    if (size[0] | size[1] | size[2]) > 0xFFFFFF:
        bits3 = [s.bit_length() for s in size]
        bitsize = 0
    else:
        bits3 = None
        bitsize = (size[0] * size[1] * size[2]).bit_length()
    s1, s2 = size[1], size[2]
    m0, m1, m2 = minint
    smaller = MAGICINTS[max(FIRSTIDX, smallidx - 1)] // 2
    smallnum = MAGICINTS[smallidx] // 2
    small = MAGICINTS[smallidx]
    out = [0] * (3 * n)
    from_bytes = int.from_bytes
    pos = 0                                           # in bits

    def bits(nbits: int) -> int:                      # the next nbits, the first of them the most significant
        nonlocal pos
        end = pos + nbits
        v = from_bytes(data[pos >> 3:(end + 7) >> 3], "big") >> (-end & 7)
        pos = end
        return v & ((1 << nbits) - 1)

    def packed(nbits: int) -> int:                    # as receiveints: whole bytes, the first the least significant
        nonlocal pos
        full, rest = nbits >> 3, nbits & 7
        end = pos + nbits
        v = from_bytes(data[pos >> 3:(end + 7) >> 3], "big") >> (-end & 7)
        pos = end
        v &= (1 << nbits) - 1
        if not full:
            return v
        low = from_bytes((v >> rest).to_bytes(full, "big"), "little")
        return low | ((v & ((1 << rest) - 1)) << (8 * full))

    i = 0
    run = 0
    while i < n:
        if bitsize:
            v = packed(bitsize)
            v, c = divmod(v, s2)
            a, b = divmod(v, s1)
        else:
            a, b, c = bits(bits3[0]), bits(bits3[1]), bits(bits3[2])
        a += m0
        b += m1
        c += m2
        is_smaller = 0
        if bits(1):
            run = bits(5)
            is_smaller = run % 3
            run -= is_smaller
            is_smaller -= 1
        if run > 0:
            pa, pb, pc = a, b, c
            for k in range(0, run, 3):
                v = packed(smallidx)
                v, z = divmod(v, small)
                x, y = divmod(v, small)
                x += pa - smallnum
                y += pb - smallnum
                z += pc - smallnum
                j = 3 * i
                if k == 0:                            # the first of a run changes places with the atom before it
                    out[j], out[j + 1], out[j + 2] = x, y, z
                    out[j + 3], out[j + 4], out[j + 5] = pa, pb, pc
                    i += 1
                    pa, pb, pc = x, y, z
                else:
                    out[j], out[j + 1], out[j + 2] = x, y, z
                    pa, pb, pc = x, y, z
                i += 1
        else:
            j = 3 * i
            out[j], out[j + 1], out[j + 2] = a, b, c
            i += 1
        if is_smaller:
            smallidx += is_smaller
            if is_smaller < 0:
                smallnum = smaller
                smaller = MAGICINTS[smallidx - 1] // 2 if smallidx > FIRSTIDX else 0
            else:
                smaller = smallnum
                smallnum = MAGICINTS[smallidx] // 2
            small = MAGICINTS[smallidx]
    return np.array(out, dtype=np.int32).reshape(n, 3)


class XTC(Reader):
    def __init__(self, path: "str | Path") -> None:
        self.f = open(path, "rb")
        self.offsets: list[int] = []
        self.steps: list[int] = []
        self.times: list[float] = []
        size = Path(path).stat().st_size
        at = 0
        while at < size:                              # the index: headers only
            self.f.seek(at)
            head = self.f.read(92)
            magic, n, step, time = struct.unpack(">iiif", head[:16])
            if magic not in (1995, 2023):
                raise ValueError(f"not an XTC frame at byte {at}")
            self.n_atoms = n
            self.offsets.append(at)
            self.steps.append(step)
            self.times.append(time)
            if n <= 9:
                at += 56 + 12 * n
            elif magic == 1995:
                at += 92 + ((struct.unpack(">i", head[88:92])[0] + 3) & ~3)
            else:
                at += 96 + ((struct.unpack(">q", head[88:92] + self.f.read(4))[0] + 3) & ~3)
        self.n_frames = len(self.offsets)

    def box(self, i: int) -> np.ndarray:
        """The box of frame ``i``: its three vectors as rows, in angstrom."""
        self.f.seek(self.offsets[i] + 16)
        return np.frombuffer(self.f.read(36), dtype=">f4").reshape(3, 3).astype(float) * 10.0

    def frame(self, i: int) -> np.ndarray:
        self.f.seek(self.offsets[i])
        head = self.f.read(92)
        magic, n = struct.unpack(">ii", head[:8])
        if n <= 9:
            self.f.seek(self.offsets[i] + 56)
            return np.frombuffer(self.f.read(12 * n), dtype=">f4").reshape(n, 3) * np.float32(10.0)
        precision, = struct.unpack(">f", head[56:60])
        minint = struct.unpack(">iii", head[60:72])
        maxint = struct.unpack(">iii", head[72:84])
        smallidx, = struct.unpack(">i", head[84:88])
        if magic == 1995:
            count, = struct.unpack(">i", head[88:92])
        else:
            count, = struct.unpack(">q", head[88:92] + self.f.read(4))
        ints = _xtc_coords(self.f.read(count), n, minint, maxint, smallidx)
        return ints.astype(np.float32) * np.float32(10.0 / precision)


# ------------------------------------------------------------------------------------------------- TRR
class TRR(Reader):
    def __init__(self, path: "str | Path") -> None:
        self.f = open(path, "rb")
        self.index: list[tuple[int, int, int]] = []          # (where the coordinates are, their bytes, atoms)
        size = Path(path).stat().st_size
        at = 0
        while at < size:
            self.f.seek(at)
            magic, slen = struct.unpack(">ii", self.f.read(8))
            if magic != 1993:
                raise ValueError(f"not a TRR frame at byte {at}")
            strlen, = struct.unpack(">i", self.f.read(4))
            self.f.seek((strlen + 3) & ~3, 1)
            sizes = struct.unpack(">13i", self.f.read(52))
            ir, e, box, vir, pres, top, sym, x, v, fsz, natoms, step, nre = sizes
            real = (box // 9) if box else (x // (3 * natoms))  # 4 or 8 bytes
            body = self.f.tell() + 2 * real
            self.index.append((body + ir + e + box + vir + pres + top + sym, x, natoms))
            at = body + ir + e + box + vir + pres + top + sym + x + v + fsz
        self.n_frames = len(self.index)
        self.n_atoms = self.index[0][2]

    def frame(self, i: int) -> np.ndarray:
        where, nbytes, natoms = self.index[i]
        if not nbytes:
            raise ValueError(f"frame {i} holds no coordinates")
        self.f.seek(where)
        kind = ">f4" if nbytes == 12 * natoms else ">f8"
        return (np.frombuffer(self.f.read(nbytes), dtype=kind).reshape(natoms, 3) * 10.0).astype(np.float32)


# ------------------------------------------------------------------------------------------------- DCD
class DCD(Reader):
    def __init__(self, path: "str | Path") -> None:
        raw = open(path, "rb").read(4)
        e = "<" if struct.unpack("<i", raw)[0] == 84 else ">"
        if struct.unpack(e + "i", raw)[0] != 84:
            raise ValueError("not a DCD file with 32-bit record markers")
        with open(path, "rb") as f:
            f.seek(4)
            if f.read(4) != b"CORD":
                raise ValueError("not a coordinate DCD")
            icntrl = struct.unpack(e + "20i", f.read(80))
            f.seek(4, 1)
            title, = struct.unpack(e + "i", f.read(4))
            f.seek(title + 4, 1)
            f.seek(4, 1)
            n, = struct.unpack(e + "i", f.read(4))
            f.seek(4, 1)
            start = f.tell()
        if icntrl[8]:
            raise ValueError("a DCD with fixed atoms is not read")
        charmm = icntrl[19] != 0
        cell = charmm and icntrl[10] != 0
        four = charmm and icntrl[11] != 0
        fields = ([("c0", e + "i4"), ("cell", e + "f8", 6), ("c1", e + "i4")] if cell else [])
        for axis in "xyz" + ("w" if four else ""):
            fields += [(axis + "0", e + "i4"), (axis, e + "f4", n), (axis + "1", e + "i4")]
        dtype = np.dtype(fields)
        self.n_atoms = n
        self.n_frames = (Path(path).stat().st_size - start) // dtype.itemsize
        self.data = np.memmap(path, dtype=dtype, mode="r", offset=start, shape=(self.n_frames,))

    def frame(self, i: int) -> np.ndarray:
        rec = self.data[i]
        return np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float32)


# ------------------------------------------------------------------------------------- AMBER NetCDF (NetCDF-3)
class NetCDF(Reader):
    """The ``coordinates`` variable of an AMBER trajectory in the classic or 64-bit-offset form."""

    def __init__(self, path: "str | Path") -> None:
        with open(path, "rb") as f:
            head = f.read(1 << 16)
        if head[:3] != b"CDF" or head[3] not in (1, 2):
            raise ValueError("not a NetCDF-3 file (an HDF5-based NetCDF-4 file needs another reader)")
        wide = head[3] == 2
        at = 4

        def integer() -> int:
            nonlocal at
            at += 4
            return struct.unpack(">i", head[at - 4:at])[0]

        def name() -> str:
            nonlocal at
            length = integer()
            text = head[at:at + length].decode()
            at += (length + 3) & ~3
            return text

        def attributes() -> dict:
            nonlocal at
            tag, count = integer(), integer()
            out = {}
            for _ in range(count):
                key = name()
                kind, length = integer(), integer()
                width = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}[kind]
                raw = head[at:at + length * width]
                at += (length * width + 3) & ~3
                out[key] = raw.decode() if kind == 2 else np.frombuffer(raw, dtype={1: ">i1", 3: ">i2", 4: ">i4", 5: ">f4", 6: ">f8"}[kind])
            return out

        numrecs = integer()
        tag, ndims = integer(), integer()
        dims = [(name(), integer()) for _ in range(ndims)]
        attributes()
        tag, nvars = integer(), integer()
        recsize, found = 0, None
        for _ in range(nvars):
            key = name()
            dimids = [integer() for _ in range(integer())]
            atts = attributes()
            kind, vsize = integer(), integer()
            if wide:
                at += 8
                begin = struct.unpack(">q", head[at - 8:at])[0]
            else:
                begin = integer()
            record = bool(dimids) and dims[dimids[0]][1] == 0
            if record:
                recsize += vsize
            if key == "coordinates":
                found = (begin, kind, [dims[d][1] for d in dimids], atts)
        if found is None:
            raise ValueError("no coordinates in this NetCDF file")
        begin, kind, shape, atts = found
        self.n_frames, self.n_atoms = numrecs, shape[1]
        self.scale = float(atts["scale_factor"][0]) if "scale_factor" in atts else 1.0
        dtype = np.dtype([("xyz", ">f4" if kind == 5 else ">f8", (self.n_atoms, 3)), ("rest", "V%d" % (recsize - self.n_atoms * 3 * (4 if kind == 5 else 8)))])
        self.data = np.memmap(path, dtype=dtype, mode="r", offset=begin, shape=(numrecs,))

    def frame(self, i: int) -> np.ndarray:
        x = self.data[i]["xyz"].astype(np.float32)
        return x * np.float32(self.scale) if self.scale != 1.0 else x


def open_trajectory(path: "str | Path") -> Reader:
    kind = {"xtc": XTC, "trr": TRR, "dcd": DCD, "nc": NetCDF, "ncdf": NetCDF}.get(str(path).rsplit(".", 1)[-1].lower())
    if kind is None:
        raise ValueError(f"no reader for {path}")
    return kind(path)
