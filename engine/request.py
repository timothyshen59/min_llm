from dataclasses import dataclass, field


@dataclass
class Request:
    req_id: int
    token_ids: list[int]
    num_prompt_tokens: int
    num_computed: int = 0
    num_cached_tokens: int = 0
    chunk_len: int = 0
    block_table: list[int] = field(default_factory=list)
    status: str = "waiting"  # "waiting" | "running" | "finished"

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_pending(self) -> int:
        return self.num_tokens - self.num_computed

    @property
    def num_generated_tokens(self) -> int:
        return max(0, self.num_tokens - self.num_prompt_tokens)

    @property
    def generated_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def is_final_prefill_chunk(self) -> bool:
        return (self.num_computed + self.chunk_len) >= self.num_tokens

    def required_blocks(self, block_size: int, end_pos: int | None = None) -> int:
        target = self.num_computed + self.chunk_len if end_pos is None else end_pos
        return (target + block_size - 1) // block_size

    def slot_mapping_at(self, pos: int, block_size: int) -> int:
        block_id = self.block_table[pos // block_size]
        return block_id * block_size + (pos % block_size)
