import argparse
import multiprocessing
import os
import subprocess
import sys

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dp-size",
        type=int,
        required=True,
        help="Data parallel size."
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallel size."
    )
    parser.add_argument(
        "--dp-size-local",
        type=int,
        default=-1,
        help="Local data parallel size."
    )
    parser.add_argument(
        "--dp-rank-start",
        type=int,
        default=0,
        help="Starting rank for data parallel."
    )
    parser.add_argument(
        "--dp-address",
        type=str,
        required=True,
        help="IP address for data parallel master node."
    )
    parser.add_argument(
        "--dp-rpc-port",
        type=str,
        default=12345,
        help="Port for data parallel master node."
    )
    parser.add_argument(
        "--vllm-start-port",
        type=int,
        default=9000,
        help="Starting port for the engine."
    )
    parser.add_argument(
        "--device-offset",
        type=int,
        default=0,
        help="First local NPU id to expose; lets P and D on one host use "
             "disjoint device sets."
    )
    parser.add_argument(
        "--hccl-base-port",
        type=int,
        default=60000,
        help="Base HCCL_IF_BASE_PORT; each DP rank adds 20."
    )
    return parser.parse_args()

args = parse_args()
dp_size = args.dp_size
tp_size = args.tp_size
dp_size_local = args.dp_size_local
if dp_size_local == -1:
    dp_size_local = dp_size
dp_rank_start = args.dp_rank_start
dp_address = args.dp_address
dp_rpc_port = args.dp_rpc_port
vllm_start_port = args.vllm_start_port
device_offset = args.device_offset
hccl_base_port_start = args.hccl_base_port

def run_command(visible_devices, dp_rank, vllm_engine_port, hccl_base_port=60000):
    import os
    os.environ["HCCL_IF_BASE_PORT"] = str(hccl_base_port)
    command = [
        "bash",
        "./p0_mooncake_50G_SSD.sh",
        visible_devices,
        str(vllm_engine_port),
        str(dp_size),
        str(dp_rank),
        dp_address,
        dp_rpc_port,
        str(tp_size),
    ]
    subprocess.run(command, check=True)

if __name__ == "__main__":
    template_path = "./p0_mooncake_50G_SSD.sh"
    if not os.path.exists(template_path):
        print(f"Template file {template_path} does not exist.")
        sys.exit(1)

    processes = []
    num_cards = dp_size_local * tp_size
    for i in range(dp_size_local):
        dp_rank = dp_rank_start + i
        hccl_base_port = hccl_base_port_start + dp_rank * 20
        vllm_engine_port = vllm_start_port + i
        first_device = device_offset + i * tp_size
        visible_devices = ",".join(str(x) for x in range(first_device, first_device + tp_size))
        process = multiprocessing.Process(target=run_command,
                                        args=(visible_devices, dp_rank,
                                                vllm_engine_port, hccl_base_port))
        processes.append(process)
        process.start()

    for process in processes:
        process.join()
