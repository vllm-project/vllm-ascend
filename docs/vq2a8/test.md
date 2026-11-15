[root@controller vllm-ascend-vq2a8]# python -m pip install -r tools/tests/requirements-evalscope.txt
Looking in indexes: https://repo.huaweicloud.com/repository/pypi/simple, https://mirrors.huaweicloud.com/ascend/repos/pypi
Collecting evalscope==1.12.0 (from -r tools/tests/requirements-evalscope.txt (line 1))
  Using cached https://repo.huaweicloud.com/repository/pypi/packages/cb/c8/5471127c8b570b3512d4d4c05e926e710606906c1631032718503442679f/evalscope-1.12.0-py3-none-any.whl (4.6 MB)
Collecting pyarrow<26 (from -r tools/tests/requirements-evalscope.txt (line 3))
  Downloading https://repo.huaweicloud.com/repository/pypi/packages/c1/b2/cdc98ecf1a6408280bc3a6a07054cdd99a3f4670acc0545d383ce113e87d/pyarrow-25.0.1-cp311-cp311-manylinux_2_28_aarch64.whl (46.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╸ 46.3/46.8 MB 55.1 kB/s eta 0:00:10
ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE. If you have updated the package versions, please update the hashes. Otherwise, examine the package contents carefully; someone may have tampered with them.
    pyarrow<26 from https://repo.huaweicloud.com/repository/pypi/packages/c1/b2/cdc98ecf1a6408280bc3a6a07054cdd99a3f4670acc0545d383ce113e87d/pyarrow-25.0.1-cp311-cp311-manylinux_2_28_aarch64.whl#sha256=880523be3d29efcf83d3998835d206118ccf35e3871dbd2fb60408cf6b007a80 (from -r tools/tests/requirements-evalscope.txt (line 3)):
        Expected sha256 880523be3d29efcf83d3998835d206118ccf35e3871dbd2fb60408cf6b007a80
             Got        57a814c3e735aab47e901bcbb1b2ebe006e66614f89803ddecbe57007a6b4e54
