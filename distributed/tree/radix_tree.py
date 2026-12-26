from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(eq=False)
class RadixNode:
    block_hash: int
    parent: RadixNode | None = None
    children: dict[int, RadixNode] = field(default_factory=dict)
    workers: set[int] = field(default_factory=set)


class RadixTree:
    def __init__(self, root_hash: int = -1) -> None:
        self.root = RadixNode(block_hash=root_hash)
        self._nodes: dict[int, RadixNode] = {root_hash: self.root}

    def get(self, block_hash: int) -> RadixNode | None:
        """O(1) average lookup by block_hash."""
        return self._nodes.get(block_hash)

    def insert_node(
        self,
        block_hash: int,
        parent_hash: int,
        worker_id: int | None = None,
    ) -> RadixNode:
        """O(1) average individual node insert/attach (safe for out-of-order events)."""
        node = self._nodes.get(block_hash)
        parent = self._nodes.get(parent_hash)

        if parent is None:
            parent = RadixNode(block_hash=parent_hash)
            self._nodes[parent_hash] = parent

        if node is None:
            node = RadixNode(block_hash=block_hash, parent=parent)
            self._nodes[block_hash] = node
        else:
            if node.parent is not None and node.parent is not parent:
                node.parent.children.pop(block_hash, None)
            node.parent = parent

        parent.children[block_hash] = node

        if worker_id is not None:
            node.workers.add(worker_id)

        return node

    def remove_worker(self, block_hash: int, worker_id: int) -> bool:
        """O(1) average ownership removal without pruning."""
        node = self._nodes.get(block_hash)
        if node is None:
            return False
        node.workers.discard(worker_id)
        return True

    def prune_leaf(self, block_hash: int) -> bool:
        """O(1) average prune of an empty leaf node (never prunes root)."""
        node = self._nodes.get(block_hash)
        if node is None or node is self.root:
            return False
        if node.workers or node.children:
            return False

        if node.parent is not None:
            node.parent.children.pop(block_hash, None)
        self._nodes.pop(block_hash, None)
        return True

    def prune_ancestors(self, node: RadixNode | None) -> int:
        """O(tree depth) upward pruning of empty nodes."""
        pruned = 0
        curr = node
        while curr is not None and curr is not self.root:
            if curr.workers or curr.children:
                break
            parent = curr.parent
            if parent is not None:
                parent.children.pop(curr.block_hash, None)
            self._nodes.pop(curr.block_hash, None)
            pruned += 1
            curr = parent
        return pruned

    def evict_worker(self, block_hash: int, worker_id: int) -> int:
        """Remove worker ownership and recursively prune any now-empty ancestors."""
        node = self._nodes.get(block_hash)
        if node is None:
            return 0
        node.workers.discard(worker_id)
        return self.prune_ancestors(node)

    def match_prefix(self, block_hashes: list[int]) -> list[RadixNode]:
        """O(k) walk along exact consecutive block hashes starting from root."""
        matched: list[RadixNode] = []
        curr = self.root
        for h in block_hashes:
            nxt = curr.children.get(h)
            if nxt is None:
                break
            matched.append(nxt)
            curr = nxt
        return matched
