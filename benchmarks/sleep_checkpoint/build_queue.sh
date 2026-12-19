#!/bin/bash
set -eu
site=$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
inc=$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')
g++ -std=c++17 -Wl,-z,defs -fPIC -shared -O1 -I"$inc" -I"$site/torch/include" -I"$site/torch/include/torch/csrc/api/include" \
 -I"$site/torch_npu/include" -I"$ASCEND_HOME_PATH/include" queue_context.cpp \
 -L"$site/torch/lib" -L"$site/torch_npu/lib" -L"$ASCEND_HOME_PATH/lib64" \
 -lascendcl -ltorch_npu -ltorch_cpu -lc10 -o libqueue_context.so.new
mv libqueue_context.so.new libqueue_context.so
