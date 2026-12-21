"""Reproductions for docs/REVIEW.md findings 1 and 3.

Both run with no torch dependency: request.py, block_manager.py, and
scheduler.py are plain Python.
"""

from engine.block_manager import BlockManager
from engine.request import Request
from engine.scheduler import Scheduler


def test_request_survives_its_first_decode_step_after_prefill():
    """Finding 1: num_computed was double-incremented at the prefill-to-decode
    transition, so the very next decode round indexed token_ids one past the
    end.
    """
    bm = BlockManager(num_blocks=64, block_size=16)
    sched = Scheduler(bm, max_num_batched_tokens=4096, max_chunk_tokens=4096)
    req = Request(req_id=1, token_ids=[10, 11, 12, 13], num_prompt_tokens=4)
    sched.add(req)

    decode_reqs, prefill_reqs = sched.schedule()
    sched.postprocess(decode_reqs, prefill_reqs, next_tokens=[999])
    assert len(req.token_ids) == req.num_computed + 1, (
        "exactly one sampled-but-not-yet-computed token should be pending "
        "at the start of a decode round"
    )

    decode_reqs, prefill_reqs = sched.schedule()
    assert decode_reqs == [req]
    pos = req.num_computed
    req.token_ids[pos]  # must not raise IndexError


def test_can_append_reports_a_block_boundary_correctly():
    """Finding 3: can_append checked `% block_size == 1` instead of `== 0`,
    so it told the scheduler a boundary request was safe to decode with zero
    free blocks left.
    """
    bm = BlockManager(num_blocks=1, block_size=4)
    req = Request(req_id=1, token_ids=[1, 2, 3, 4], num_prompt_tokens=4)
    bm.allocate(req)
    assert len(bm.free_block_ids) == 0

    assert bm.can_append(req) is False
