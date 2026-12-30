=== "950DT Products"

    #### Pull the image

{% filter indent(4, true) %}{% include "getting_started/quick_start/ascend_image/image_download_mirror.inc.md" %}{% endfilter %}

    === "Ubuntu"

        <span id="quick-start-atlas-950dt-ubuntu"></span>

        ```bash
        export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5
        docker pull "$IMAGE"
        ```

    === "openEuler"

        <span id="quick-start-atlas-950dt-openeuler"></span>

        ```bash
        export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5-openeuler
        docker pull "$IMAGE"
        ```

    #### Start the Container {: #quick-start-atlas-950dt-container }

    ???+ note "950DT container startup requirements"

        Add `--pid=host` so that the container can see the host PID namespace. Because CPU binding is enabled by default on ARM-based 950DT Products servers and pins the host `uvb_poll_window_thread` threads, the container must be able to see the host PID namespace; without `--pid=host`, vLLM Ascend logs `uvb_poll_window_thread not found` at startup. See [CPU Binding](../user_guide/feature_guide/cpu_binding.md#requirements).

    === "Ubuntu"

        ```bash
        export MODEL_CACHE="${HOME}/.cache"

        mkdir -p "$MODEL_CACHE"

        docker run --rm \
            --name vllm-ascend \
            --net=host \
            --pid=host \
            --shm-size=1g \
            -e ASCEND_VISIBLE_DEVICES=0 \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
            -v "$MODEL_CACHE:/root/.cache" \
            -it "$IMAGE" bash
        ```

    === "openEuler"

        ```bash
        export MODEL_CACHE="${HOME}/.cache"

        mkdir -p "$MODEL_CACHE"

        docker run --rm \
            --name vllm-ascend \
            --net=host \
            --pid=host \
            --shm-size=1g \
            -e ASCEND_VISIBLE_DEVICES=0 \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
            -v "$MODEL_CACHE:/root/.cache" \
            -it "$IMAGE" bash
        ```
