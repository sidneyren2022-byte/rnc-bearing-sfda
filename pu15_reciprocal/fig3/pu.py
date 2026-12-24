"""Read only the original development windows. Never materialize test arrays."""

import hashlib

import numpy as np

FS = 64000
N = 2048
C = "N15_M07_F10"
CLASSES = ("Healthy", "OR", "IR")
BEARINGS = (
    "K001",
    "KA04",
    "KI04",
    "K002",
    "KA15",
    "KI14",
    "K003",
    "KA16",
    "KI16",
    "K004",
    "KA22",
    "KI18",
    "K005",
    "KA30",
    "KI21",
)
# TRAIN was computed on records 1–14 after matching all 20 of the reference P0 to S5.
FORMAL_FULL = "2fd106cac5a1c8626c8ddfa3e7a2801d11d090add8a114543428aa0acd5b9525"
TRAIN = "6baf074bd99f368a357a59958288c858eb5a5f2a3ab4eceed4e6b6acb432ae79"
BATCH = "2af202f0e8a8a3d12a09ad79baf9a3c61154fb5d5646018a7b91b240371345d2"
ANCHOR = "d798862cddf72224564ceea0fa6c9476f872e3fa3c9c003c29ef91a1a236d488"
SHAPE = (15, 14, 20, N)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()
