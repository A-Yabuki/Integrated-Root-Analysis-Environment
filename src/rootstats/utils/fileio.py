import io

import numpy as np
import numpy.typing as npt


def compress_mem_npz(arr: npt.ArrayLike) -> bytes:
    with io.BytesIO() as bio:
        np.savez_compressed(bio, arr)
        return bio.getvalue()


def decompress_mem_npz(b: bytes) -> npt.ArrayLike:
    with io.BytesIO(b) as bio:
        bio.seek(0)
        return np.load(bio)["arr_0"]


def load_csv(filepath: str):
    return np.loadtxt(open(filepath, "rb"), delimiter=",", skiprows=1)
