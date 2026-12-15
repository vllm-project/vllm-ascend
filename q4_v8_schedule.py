"""Check the CANN BF16 schedule contract before reusing it between Qwen4 layers."""
import hashlib
import os
from pathlib import Path


def supports_whole_query_reuse():
    root = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    suffix = "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/generic_block_sparse_attention/op_kernel"
    expected = {
        "generic_block_sparse_attention_fd_utils.h": "e31b5db3699f303bbf59c49863a19dfc88d7aad97ac0eb4db160a4643bb84500",
        "arch35/generic_block_sparse_attention_kernel_arch35.h": "8bfaba690655b925bef70ebb418594adbb9bfb4f2c8f56fa860961010d15d69a",
        "generic_block_sparse_attention_metadata_kernel.h": "6baba31ba351e1fab41674fc803081a3ecb14b1674dd0f5e5ddec47e48d394a9",
    }
    try:
        return all(hashlib.sha256((root / suffix / name).read_bytes()).hexdigest() == digest
                   for name, digest in expected.items())
    except OSError:
        return False
