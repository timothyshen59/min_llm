from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig

from .attention import AttentionBackend, AttentionMetadata
from .kv_cache import KVCachePool, store_kvcache


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self.register_buffer("inv_freq", self._compute_inv_freq(), persistent=False)

    def _compute_inv_freq(self) -> torch.Tensor:
        exponents = torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
        return 1.0 / (self.theta**exponents)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self.inv_freq = self._compute_inv_freq().to(self.inv_freq.device)
        return self

    def forward(
        self,
        q: torch.Tensor,         # [N, num_heads, head_dim]
        k: torch.Tensor,         # [N, num_kv_heads, head_dim]
        positions: torch.Tensor, # [N]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions.to(torch.float32), self.inv_freq)  # [N, head_dim // 2]
        emb = torch.cat([freqs, freqs], dim=-1)[:, None, :]              # [N, 1, head_dim]
        cos = emb.cos().to(q.dtype)
        sin = emb.sin().to(q.dtype)

        q_rot = self._rotate_half(q)
        k_rot = self._rotate_half(k)
        q_out = (q * cos) + (q_rot * sin)
        k_out = (k * cos) + (k_rot * sin)
        return q_out, k_out

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([-x2, x1], dim=-1)


class MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class Attention(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        qkv_bias: bool = False,
        window_left: int = -1,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window_left = window_left

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedding(head_dim=head_dim, theta=rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        pool: KVCachePool,
        attn: AttentionBackend,
        meta: AttentionMetadata,
    ) -> torch.Tensor:
        n = x.shape[0]
        q = self.q_proj(x).view(n, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(n, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(n, self.num_kv_heads, self.head_dim)

        q, k = self.rotary_emb(q, k, positions)
        store_kvcache(k, v, pool, self.layer_idx, meta.slot_mapping)

        attn_out = attn.run(q, pool, self.layer_idx, meta, window_left=self.window_left)
        return self.o_proj(attn_out.reshape(n, self.num_heads * self.head_dim))


class DecoderLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        rms_norm_eps: float,
        qkv_bias: bool = False,
        window_left: int = -1,
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = Attention(
            layer_idx=layer_idx,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rope_theta=rope_theta,
            qkv_bias=qkv_bias,
            window_left=window_left,
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = MLP(hidden_size=hidden_size, intermediate_size=intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        pool: KVCachePool,
        attn: AttentionBackend,
        meta: AttentionMetadata,
    ) -> torch.Tensor:
        residual = x
        x = self.input_layernorm(x)
        x = self.self_attn(x, positions, pool, attn, meta)
        x = residual + x

        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = residual + x
        return x


class HFDecoderModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        rms_norm_eps: float,
        qkv_bias: bool = False,
        layer_window_lefts: list[int] | None = None,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        window_lefts = layer_window_lefts or [-1] * num_hidden_layers
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    layer_idx=i,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    rope_theta=rope_theta,
                    rms_norm_eps=rms_norm_eps,
                    qkv_bias=qkv_bias,
                    window_left=window_lefts[i],
                )
                for i in range(num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        pool: KVCachePool,
        attn: AttentionBackend,
        meta: AttentionMetadata,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, positions, pool, attn, meta)
        return self.norm(x)


class HFDecoderForCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        rms_norm_eps: float,
        qkv_bias: bool = False,
        tie_word_embeddings: bool = False,
        layer_window_lefts: list[int] | None = None,
    ):
        super().__init__()
        self.tie_word_embeddings = tie_word_embeddings
        self.model = HFDecoderModel(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            qkv_bias=qkv_bias,
            layer_window_lefts=layer_window_lefts,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        pool: KVCachePool,
        attn: AttentionBackend,
        meta: AttentionMetadata,
    ) -> torch.Tensor:
        hidden = self.model(input_ids, positions, pool, attn, meta)
        return self.lm_head(hidden)

    @classmethod
    def from_hf(
        cls,
        model_dir: str,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        tp_size: int = 1,
    ) -> "HFDecoderForCausalLM":
        cfg = AutoConfig.from_pretrained(model_dir)
        num_heads = cfg.num_attention_heads // tp_size
        num_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) // tp_size
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        # transformers 5 moved rope_theta into cfg.rope_parameters; 4.x keeps it top-level.
        rope_params = getattr(cfg, "rope_parameters", None) or {}
        fallback_theta = getattr(cfg, "rope_theta", 10000.0)
        rope_theta = rope_params.get("rope_theta", fallback_theta)
        
        rms_norm_eps = getattr(cfg, "rms_norm_eps", 1e-6)
        # Qwen2's own attention hardcodes q/k/v bias=True with no config field at
        # all; attention_bias only exists as an explicit flag on later model types.
        qkv_bias = bool(getattr(cfg, "attention_bias", cfg.model_type == "qwen2"))
        tie_embeddings = bool(getattr(cfg, "tie_word_embeddings", False))

        layer_types = getattr(cfg, "layer_types", None)
        sliding_window = getattr(cfg, "sliding_window", None)
        layer_window_lefts = []
        for i in range(cfg.num_hidden_layers):
            if layer_types and i < len(layer_types) and layer_types[i] == "sliding_attention":
                layer_window_lefts.append(sliding_window if sliding_window else -1)
            else:
                layer_window_lefts.append(-1)

        model = cls(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            num_hidden_layers=cfg.num_hidden_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            qkv_bias=qkv_bias,
            tie_word_embeddings=tie_embeddings,
            layer_window_lefts=layer_window_lefts,
        ).to(dtype=dtype, device=device)

        # Copy each shard's tensors directly into the model's existing GPU
        # storage, one shard at a time, instead of building a second
        # full-model-sized dict of GPU tensors before load_state_dict runs.
        # That second copy briefly doubles peak GPU memory to ~2x model size,
        # which OOMs a 7B+ model on a 24GB card even though the model alone
        # fits comfortably.
        model_state = model.state_dict()
        loaded_keys: set[str] = set()
        for shard_path in sorted(Path(model_dir).glob("*.safetensors")):
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    normalized = key if key.startswith("model.") or key.startswith("lm_head.") else f"model.{key}"
                    if normalized in model_state:
                        model_state[normalized].copy_(f.get_tensor(key).to(dtype=dtype, device=device))
                        loaded_keys.add(normalized)

        if tie_embeddings and "lm_head.weight" not in loaded_keys:
            model_state["lm_head.weight"].copy_(model_state["model.embed_tokens.weight"])
            loaded_keys.add("lm_head.weight")

        missing = sorted(set(model_state) - loaded_keys)
        if missing:
            raise RuntimeError(f"Missing required weights: {missing[:10]}")
        return model
