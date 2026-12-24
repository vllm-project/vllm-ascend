"""Reference packer for the MatmulSwiglu K-outer FRACTAL_NZ weight contract.

Usage: python3 mk_nz_kouter.py <data_dir>

Reads <data_dir>/x2_gm.bin (ND [N, K] bf16, gate/up tile-interleaved) and
writes <data_dir>/x2_gm_nz.bin in K-outer FRACTAL_NZ [K/16, N/16, 16, 16]:
K-fractal outer, N-fractal inner, row-major inside each 16x16 fractal. This
matches the kernel's K-outer L1 B1 layout so DataCopyInB copies contiguous
8KB bands with srcStride=dstStride=0, with no runtime ND2NZ conversion and
no large-stride gather. Callers supplying FRACTAL_NZ weights must pack with
this layout.
"""
import numpy as np, sys

d = sys.argv[1]
ND = np.fromfile(d + "/x2_gm.bin", np.uint16).reshape(-1, 4096)
N, K = ND.shape
C = 16
# K-outer NZ weight contract: [K/16, N/16, 16, 16], K-fractal outer,
# N-fractal inner, row-major inside each 16x16 fractal (elem = (n%16)*16 + k%16).
# This matches kernel B1 layout so DataCopyInB uses srcStride=dstStride=0.
nz = ND.reshape(N//C, C, K//C, C).transpose(2, 0, 1, 3).reshape(-1)
nz.tofile(d + "/x2_gm_nz.bin")
print("wrote", d + "/x2_gm_nz.bin", nz.size, "K-outer NZ [K/16,N/16,16,16]")

rr, cc = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
gnf = N // 16
want = ND[rr, cc].astype(np.int64)
# linear index in K-outer NZ for (n=rr, k=cc)
got = nz.astype(np.int64)[((cc//16)*gnf + (rr//16))*256 + (rr%16)*16 + (cc%16)]
print("verify match", int((got == want).sum()), "/", want.size)
