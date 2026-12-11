# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
add_subdirectory(mla_prolog_norm_serial/op_host)
add_subdirectory(mla_prolog_qc_qr_split_serial/op_host)
add_subdirectory(mla_prolog_matmul_v3_serial/op_host)

target_link_libraries(cust_opapi PRIVATE opapi)
