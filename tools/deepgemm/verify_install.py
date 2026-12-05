# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify the bundled DeepGEMM extension and its JIT inputs after installation."""

import argparse
import sysconfig
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path


def verify_artifacts(package_dir: Path) -> None:
    if not any((package_dir / f"_C{suffix}").is_file() for suffix in EXTENSION_SUFFIXES):
        raise RuntimeError(f"Missing bundled DeepGEMM native extension in {package_dir}")

    for header in ("mega_mhc.hpp", "fp8_gemm.hpp"):
        if not (package_dir / "include" / "deep_gemm" / header).is_file():
            raise RuntimeError(f"Missing DeepGEMM JIT header {header} in {package_dir}")


def verify_mega_mhc_jit(package) -> None:
    import torch

    rows, routes, hidden = 8, 4, 5120
    x = torch.ones((rows, hidden), dtype=torch.bfloat16, device="npu")
    residual = x.new_zeros((rows, routes, hidden))
    pre = x.new_full((rows, routes, 1), 1 / routes, dtype=torch.float32)
    post = torch.ones_like(pre)
    comb = pre.new_zeros((rows, routes, routes))
    num_mixes, eps = routes * (routes + 2), 1e-6
    output = torch.empty_like(x)

    package.mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=pre,
        post_mix=post,
        comb_res_mix=comb,
        fn=pre.new_zeros((num_mixes, routes * hidden)),
        mix_scales=pre.new_ones(3),
        mix_bases=pre.new_zeros(num_mixes),
        hc_mult=routes,
        hc_norm_eps=eps,
        hc_pre_eps=eps,
        hc_post_scale=2.0,
        sinkhorn_eps=eps,
        num_sinkhorn_iters=20,
        rmsnorm_weight=x.new_ones(hidden),
        rmsnorm_eps=eps,
        rmsnorm_scale=1.0,
        new_residual=torch.empty_like(residual),
        new_prev_mix=torch.empty_like(pre),
        new_post_mix=torch.empty_like(post),
        new_comb_res_mix=torch.empty_like(comb),
        y_bf16=output,
    )
    # Each restored residual branch is 1, and their delayed-mix weights sum to 1.
    torch.testing.assert_close(output.cpu(), torch.ones_like(output, device="cpu"), atol=0.008, rtol=0)
    print("Verified DeepGEMM MegaMHC JIT on Ascend 950")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--jit", action="store_true", help="Run MegaMHC from an installed wheel on Ascend 950")
    modes.add_argument("--artifacts-only", type=Path, metavar="PACKAGE_DIR", help="Check files without loading Torch")
    args = parser.parse_args()
    if args.artifacts_only is not None:
        verify_artifacts(args.artifacts_only)
        print(f"Verified bundled DeepGEMM files in {args.artifacts_only}")
        return

    import torch_npu  # noqa: F401 -- initialize the extension dependencies

    from vllm_ascend.third_party import deep_gemm as package

    package_dir = Path(package.__file__).resolve().parent
    import vllm_ascend

    expected_dir = Path(vllm_ascend.__file__).resolve().parent / "third_party" / "deep_gemm"
    extension_path = Path(package._C.__file__).resolve()
    if package_dir != expected_dir or extension_path.parent != package_dir:
        raise RuntimeError(f"Invalid bundled DeepGEMM extension: {extension_path}")
    if extension_path.name not in {f"_C{suffix}" for suffix in EXTENSION_SUFFIXES}:
        raise RuntimeError(f"Bundled DeepGEMM _C did not load a native extension: {extension_path}")
    verify_artifacts(package_dir)

    apis = ("mega_mhc", "batched_syrk", "batched_symm", "fp8_gemm_nt", "transform_sf_into_required_layout")
    for api in apis:
        if not callable(getattr(package, api, None)):
            raise RuntimeError(f"Bundled DeepGEMM extension is missing {api}: {extension_path}")
    print(f"Verified bundled DeepGEMM at {extension_path}")
    if args.jit:
        site_packages = Path(sysconfig.get_path("platlib")).resolve()
        if not package_dir.is_relative_to(site_packages):
            raise RuntimeError(f"DeepGEMM was imported outside the wheel environment: {package_dir}")
        verify_mega_mhc_jit(package)


if __name__ == "__main__":
    main()
