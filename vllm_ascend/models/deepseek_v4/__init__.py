CACHE_REUSE_MODEL_TYPES = ("deepseek_v4",)


def get_cache_reuse_policy():
    from .cache_reuse import DEEPSEEK_V4_CACHE_REUSE_POLICY

    return DEEPSEEK_V4_CACHE_REUSE_POLICY
