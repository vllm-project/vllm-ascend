#!/bin/bash
# Host side. Use a new container with exclusive access to one set of idle cards.
set -euo pipefail
name=${1:?new container name}
weights=${2:?absolute local path to DeepSeek-V4-Flash-w4a8-mtp}
hal=${3:?absolute path to the driver companion source directory}
executor=${4:?absolute path to checkpoint_executor.py from the restart PR}
here=$(cd "$(dirname "$0")" && pwd)
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || exit 2
test -f "$weights/config.json"
test -f "$hal/checkpoint.cpp"
test -f "$executor"
mem=640g
shm=320g
devices=(/dev/davinci{4..7})
case "${5:-tp}" in
    tp) ;;
    dp) devices=(/dev/davinci{0..7}); mem=840g; shm=400g ;;
    *) exit 2 ;;
esac
args=()
for device in "${devices[@]}"; do args+=("--device=$device"); done
docker run -d --name "$name" --network host --memory "$mem" --shm-size "$shm" --ulimit memlock=-1:-1 \
    "${args[@]}" --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
    -v /etc/hccn.conf:/etc/hccn.conf:ro \
    -v "$weights:/home/vllm/weights/DeepSeek-V4-Flash-w4a8-mtp:ro" \
    -v "$here:/benchmark:ro" -v "$hal:/companion:ro" -v "$executor:/reference.py:ro" \
    --tmpfs /tmp:exec,size=32g --tmpfs /root/.cache:exec,size=20g --tmpfs /root/ascend:exec,size=4g \
    swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend@sha256:df24f5dff49857f9526bbc63fe48bbdbf17211c1d868fdcf7416645887656769 sleep infinity
docker exec "$name" bash /benchmark/prepare.sh /companion /reference.py
