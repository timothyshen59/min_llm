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
    bm.allocate(req, num_cached_blocks=0)
    assert len(bm.free_block_ids) == 0

    assert bm.can_append(req) is False


def test_fully_cached_prompt_is_promoted_not_dropped():
    """A request whose entire prompt is a prefix-cache hit has num_pending
    == 0 immediately after allocate(). schedule() treated chunk_len <= 0 as
    "nothing to do" and dropped it from both queues, leaking the blocks its
    cache hit had just claimed a ref count on.
    """
    bm = BlockManager(num_blocks=64, block_size=16)
    sched = Scheduler(bm, max_num_batched_tokens=4096, max_chunk_tokens=4096)

    req_a = Request(req_id=0, token_ids=list(range(32)), num_prompt_tokens=32)
    sched.add(req_a)
    decode_reqs, prefill_reqs = sched.schedule()
    sched.postprocess(decode_reqs, prefill_reqs, next_tokens=[999])

    req_b = Request(req_id=1, token_ids=list(range(32)), num_prompt_tokens=32)
    sched.add(req_b)
    decode_reqs, prefill_reqs = sched.schedule()

    assert req_b in sched.running, "fully cached request must be promoted, not dropped"
    assert req_b not in sched.waiting
    assert req_b.status == "running"


def test_decode_block_promised_to_one_request_survives_the_same_round():
    """Three running requests, each holding its own block, pool fully
    exhausted. Processing the first forces a preemption to free one block;
    without reservation accounting, a later request in the same round (or
    the prefill phase right after) could see that same free block as
    available before the first request's postprocess actually consumed it,
    crashing may_append with free_block_ids empty.
    """
    bs = 4
    bm = BlockManager(num_blocks=3, block_size=bs)
    sched = Scheduler(bm, max_num_batched_tokens=4096, max_chunk_tokens=4096)

    reqs = []
    for i in range(3):
        req = Request(req_id=i, token_ids=[i * 10, i * 10 + 1, i * 10 + 2, i * 10 + 3], num_prompt_tokens=bs)
        bm.allocate(req, num_cached_blocks=0)
        req.num_computed = bs
        req.status = "running"
        reqs.append(req)
        sched.running.append(req)

    decode_reqs, prefill_reqs = sched.schedule()
    # Must not raise IndexError: deque index out of range.
    sched.postprocess(decode_reqs, prefill_reqs, next_tokens=[999] * (len(decode_reqs) + len(prefill_reqs)))


def test_resumed_request_recomputes_its_own_generated_tokens_too():
    """A request preempted mid-decode has token_ids longer than
    num_prompt_tokens (it had already generated some). deallocate() resets
    num_computed and block_table but never touches token_ids, so resuming it
    must re-prefill up to num_tokens, not stop at the original prompt length.
    Completion checks that compared against num_prompt_tokens instead of
    num_tokens declared it done (and promoted it straight to running) the
    moment the original prompt was recomputed, silently dropping its own
    previously-generated tokens' KV content.
    """
    bs = 4
    bm = BlockManager(num_blocks=64, block_size=bs)
    sched = Scheduler(bm, max_num_batched_tokens=4096, max_chunk_tokens=4096)

    req = Request(req_id=0, token_ids=[1, 2, 3, 4], num_prompt_tokens=4)
    sched.add(req)
    decode_reqs, prefill_reqs = sched.schedule()
    sched.postprocess(decode_reqs, prefill_reqs, next_tokens=[100])
    for _ in range(2):
        decode_reqs, prefill_reqs = sched.schedule()
        sched.postprocess(decode_reqs, prefill_reqs, next_tokens=[200])
    assert req.num_tokens == 7  # 4 prompt + 3 generated, confirms the setup

    sched.running.remove(req)
    sched.preempt(req)
    assert req.num_computed == 0 and req.block_table == []

    sched.max_chunk_tokens = 5  # force the 7-token catch-up across >1 chunk
    decode_reqs, prefill_reqs = sched.schedule()
    sched.postprocess(decode_reqs, prefill_reqs, next_tokens=[999] * (len(decode_reqs) + len(prefill_reqs)))

    # Must not have been declared done, and promoted to running, the moment
    # num_computed passed the original prompt length (4) -- only once it
    # reached the true num_tokens (7) should it be treated as complete.
    assert req.num_computed >= 7, (
        f"resumed request stopped at num_computed={req.num_computed}, short of its "
        f"true num_tokens; it was treated as fully re-prefilled too early"
    )


def test_half_prefilled_head_is_not_starved_by_a_later_preemption():
    """preempt() always pushed to the front of waiting. A request mid
    chunked-prefill, already holding blocks, sitting at the front, could get
    pushed behind a newly-preempted request that then fails its own
    can_allocate check every round (needing more blocks than are free) --
    the while loop in schedule()'s prefill phase breaks on that first
    failure, so the half-prefilled request never gets another turn.
    """
    bs = 4
    bm = BlockManager(num_blocks=3, block_size=bs)
    sched = Scheduler(bm, max_num_batched_tokens=2, max_chunk_tokens=2)

    p = Request(req_id=0, token_ids=list(range(100, 108)), num_prompt_tokens=8)
    sched.add(p)
    decode_reqs, prefill_reqs = sched.schedule()
    sched.postprocess(decode_reqs, prefill_reqs, next_tokens=[999] * len(prefill_reqs))
    assert p.num_computed == 2 and p.block_table  # confirms real progress before the preemption

    q = Request(req_id=1, token_ids=[500, 501, 502, 503], num_prompt_tokens=4)
    bm.allocate(q, num_cached_blocks=0)
    q.num_computed = 4
    q.status = "running"
    sched.running.append(q)
    sched.preempt(q)

    assert sched.waiting[0] is p, "a request already holding progress must keep priority"

    for _ in range(4):
        decode_reqs, prefill_reqs = sched.schedule()
        if decode_reqs or prefill_reqs:
            sched.postprocess(decode_reqs, prefill_reqs, next_tokens=[999] * (len(decode_reqs) + len(prefill_reqs)))

    assert p.num_computed >= p.num_prompt_tokens, "P must have been able to keep making progress, not stall"
