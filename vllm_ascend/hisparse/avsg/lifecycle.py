"""Batch the AVSG adapter's per-request metadata comparisons before native AVSG Match."""
import triton
import triton.language as tl


@triton.jit
def _update_plan_rows(previous, previous_source, old_state, old_epochs, old_capture,
                    new_source, state, epochs, capture, first, active, saved_active, status,
                    cols: tl.constexpr, src_stride: tl.constexpr, src_col_stride: tl.constexpr, saved_stride: tl.constexpr,
                    page: tl.constexpr, tile: tl.constexpr, status_width: tl.constexpr, status_tile: tl.constexpr):
    row = tl.program_id(0)
    prior = tl.load(previous + row)
    start = tl.load(first + row)
    state_id = tl.load(state + row)
    epoch = tl.load(epochs + row)
    changed = ((start < prior) | (state_id != tl.load(old_state + row))
               | (epoch != tl.load(old_epochs + row)) | (tl.load(old_capture) != tl.load(capture)))
    prior_pages = (tl.maximum(prior, 0) + page - 1) // page
    for offset in range(0, cols, tile):
        col = offset + tl.arange(0, tile)
        src = tl.load(new_source + row * src_stride + col * src_col_stride, mask=col < cols, other=0)
        addr = previous_source + row * saved_stride + col
        last = tl.load(addr, mask=col < cols, other=0)
        changed |= tl.max(((col < prior_pages) & (src != last)).to(tl.int32), 0) != 0
        tl.store(addr, src, mask=col < cols)
    if changed:
        for offset in range(0, status_width, status_tile):
            word = offset + tl.arange(0, status_tile)
            tl.store(status + row * status_width + word, -1, mask=word < status_width)
    tl.store(previous + row, start + 1)
    tl.store(old_state + row, state_id)
    tl.store(old_epochs + row, epoch)
    tl.store(saved_active + row, tl.load(active + row))


def update_plan_rows(group, source, state, epochs, capture, first, active):
    rows, cols = source.shape
    width = group.status.size(1)
    tile = min(triton.next_power_of_2(cols), 1024)
    _update_plan_rows[(rows,)](group.previous, group.previous_source, group.state, group.epochs,
                            group.last_epoch, source, state, epochs, capture, first, active,
                            group.active, group.status, cols, source.stride(0), source.stride(1), group.previous_source.stride(0),
                            group.page_size, tile, width, min(triton.next_power_of_2(width), 1024))
    # All rows must have read the old scalar epoch before it changes.
    group.last_epoch.copy_(capture)
