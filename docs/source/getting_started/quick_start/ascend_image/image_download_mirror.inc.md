??? tip "If downloads from quay.io are slow or time out"

    Run only the `export IMAGE=...` line for your operating system below. Then use one of these mirrors in place of the default pull command.

    **DaoCloud**

    ```bash
    export IMAGE="m.daocloud.io/$IMAGE"
    docker pull "$IMAGE"
    ```

    **Nanjing University**

    ```bash
    export IMAGE="quay.nju.edu.cn/${IMAGE#quay.io/}"
    docker pull "$IMAGE"
    ```

    Both commands preserve the full image tag, including hardware and OS suffixes. Continue to **Start the Container** in the same shell so `docker run` uses the image you pulled. To switch mirrors, first reset `IMAGE` with the original `export` line.

    For hosts without internet access, see [Load Docker images offline](../faqs.md#load-docker-images-for-offline-environment).
