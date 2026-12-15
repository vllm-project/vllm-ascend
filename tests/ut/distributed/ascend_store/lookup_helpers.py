# SPDX-License-Identifier: Apache-2.0


def complete_memcache_lookup(scheduler, request, num_computed_tokens):
    result = scheduler.get_num_new_matched_tokens(request, num_computed_tokens)
    if result[0] is not None:
        return result
    assert result == (None, False)
    _, future = scheduler._lookup_jobs[request.request_id]
    future.result(timeout=5)
    return scheduler.get_num_new_matched_tokens(request, num_computed_tokens)
