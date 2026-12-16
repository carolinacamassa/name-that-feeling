"""Blocks of sampling work run side by side, with their results kept in block order.

A sampling script splits its indices into blocks, and each block's work (one or more remote
calls) runs on its own thread, so with one container per thread the blocks generate at the
same time. Results are handed to the writer strictly in block order, each as soon as it and
every block before it have finished, so the file on disk always holds a prefix of the full
run and a rerun can resume from its length.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

Block = TypeVar("Block")
Result = TypeVar("Result")


def run_in_order(
    work: Callable[[Block], Result],
    blocks: Sequence[Block],
    workers: int,
    write: Callable[[Block, Result], None],
) -> None:
    """Run ``work`` on every block, at most ``workers`` at a time, and call ``write(block,
    result)`` in the order of ``blocks``.

    If a block fails, the blocks before it are still written, the blocks not yet started are
    cancelled, and the error is raised once the running ones have returned; their results are
    not written, since a block after a missing one cannot be.
    """
    if not blocks:
        return
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(blocks)))) as pool:
        futures = [pool.submit(work, block) for block in blocks]
        try:
            for block, future in zip(blocks, futures):
                write(block, future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
