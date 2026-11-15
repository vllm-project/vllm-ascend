Installing collected packages: numpy, ml_dtypes
  Attempting uninstall: numpy
    Found existing installation: numpy 1.26.4
    Uninstalling numpy-1.26.4:
      Successfully uninstalled numpy-1.26.4
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
ms-service-profiler 26.0.0 requires msguard, which is not installed.
flash-linear-attention-npu-a5 26.9.1+deva4a7958 requires expecttest, which is not installed.
mindstudio-kl 26.2.0 requires numpy<=1.26.4, but you have numpy 2.4.6 which is incompatible.
vllm-ascend 0.1.dev5951+gbff247970 requires memcache_hybrid==1.2.0, but you have memcache-hybrid 1.3.0 which is incompatible.
vllm-ascend 0.1.dev5951+gbff247970 requires memfabric_hybrid==1.2.0, but you have memfabric-hybrid 1.3.0 which is incompatible.
vllm-ascend 0.1.dev5951+gbff247970 requires torch-npu==2.10.0.post4, but you have torch-npu 2.10.0.post7 which is incompatible.
vllm-ascend 0.1.dev5951+gbff247970 requires triton-ascend==3.2.2, but you have triton-ascend 3.6.0+dev20261007182438 which is incompatible.
scipy 1.13.1 requires numpy<2.3,>=1.22.4, but you have numpy 2.4.6 which is incompatible.
triton-ascend 3.6.0+dev20261007182438 requires numpy==1.26.4, but you have numpy 2.4.6 which is incompatible.
mistral-common 1.12.0 requires numpy<2.4,>=1.25; python_version <= "3.12", but you have numpy 2.4.6 which is incompatible.
vllm 0.30.0+empty requires fastapi[standard]<0.137.0,>=0.133.0, but you have fastapi 0.123.10 which is incompatible.
vllm 0.30.0+empty requires starlette>=1.0.1, but you have starlette 0.50.0 which is incompatible.
ais-bench-benchmark 3.1.20260630 requires numpy<2.0.0,>=1.23.4, but you have numpy 2.4.6 which is incompatible.
Successfully installed ml_dtypes-0.6.0 numpy-2.4.6
