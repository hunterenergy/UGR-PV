"""UGR-PV forecaster. All text and FFN weights come from the frozen local Llama.

24-hour power patches at stride 12, contiguous equal
FFN partitions, sigmoid routing and sign-based load correction. The top-2 mask
is applied inside the original SwiGLU width before the frozen down projection.
This avoids copying expert matrices or dispatching individual tokens in Python.
It gives sparse expert outputs but does not claim sparse-kernel speedups.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute
from transformers.models.llama.modeling_llama import LlamaModel, apply_rotary_pos_emb


class _Layer(nn.Module):
    def __init__(self, layer, moe, ia3):
        super().__init__()
        att, ffn = layer.self_attn, layer.mlp
        self.d = att.head_dim
        self.nq, self.nk = att.q_proj.out_features, att.k_proj.out_features
        self.width, hidden = ffn.up_proj.weight.shape
        self.pre = layer.input_layernorm
        self.post = layer.post_attention_layernorm
        self.out = att.o_proj
        self.down = ffn.down_proj
        self.qkv = nn.Parameter(torch.cat([att.q_proj.weight, att.k_proj.weight,
                                          att.v_proj.weight], dim=0), requires_grad=False)
        self.gate_up = nn.Parameter(torch.cat([ffn.gate_proj.weight, ffn.up_proj.weight],
                                             dim=0), requires_grad=False)
        self.moe, self.ia3 = moe, ia3
        if ia3:
            self.kv_scale = nn.Parameter(torch.ones(2, self.nk))
            self.ffn_scale = nn.Parameter(torch.ones(self.width))
        if moe:
            if self.width % 16:
                raise ValueError("Llama FFN intermediate_size must divide into 16 experts")
            self.router = nn.Linear(hidden, 15, bias=False)
            self.register_buffer("load_bias", torch.zeros(15))

    def forward(self, x, cos, sin, attn, valid, bias, past, save_kv):
        b, n, h = x.shape
        q, k, v = F.linear(self.pre(x), self.qkv).split([self.nq, self.nk, self.nk], -1)
        if self.ia3:
            sk, sv = self.kv_scale.to(k.dtype).unbind()
            k, v = k * sk, v * sv
        q, k, v = (t.reshape(b, n, -1, self.d).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past is not None:
            k = torch.cat([past[0].expand(b, -1, -1, -1), k], dim=2)
            v = torch.cat([past[1].expand(b, -1, -1, -1), v], dim=2)
        cache = (k, v) if save_kv else None
        # Native GQA is efficient with causal Flash SDPA. Explicit expansion for
        # a padded mask also lets SDPA select memory-efficient attention kernels.
        if self.nq != self.nk:
            k = k.repeat_interleave(self.nq // self.nk, dim=1)
            v = v.repeat_interleave(self.nq // self.nk, dim=1)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=attn,
                                            is_causal=attn is None,
                                            enable_gqa=(q.size(1) != k.size(1)))
        x = x + self.out(z.transpose(1, 2).reshape(b, n, -1))
        y = self.post(x)
        g, u = F.linear(y, self.gate_up).chunk(2, dim=-1)
        yff = F.silu(g) * u
        if self.ia3:
            yff = yff * self.ffn_scale.to(yff.dtype)
        load = None
        if self.moe:
            scores = F.linear(y, self.router.weight.to(y.dtype)).float().sigmoid()
            chosen = (scores + bias).topk(2, dim=-1).indices
            weights = F.normalize(scores.gather(-1, chosen), p=1, dim=-1)
            sparse = torch.zeros_like(scores).scatter(-1, chosen, weights)
            if self.training:
                used = sparse.detach().ne(0)
                if valid is not None:
                    used = used & valid[..., None]
                load = used.sum((0, 1), dtype=torch.float32)
            coeff = F.pad(sparse, (1, 0), value=1).to(yff.dtype)
            yff = (yff.view(b, n, 16, -1) * coeff[..., None]).reshape(b, n, -1)
        return x + self.down(yff), load, cache


class Forecaster(nn.Module):
    """Inputs are full text (unpadded, left or right padded) and [B,168] power.

    Call eval() and use inference_mode() when producing paired utility labels.
    For items with a common prefix, use encode_prefix() over unpadded inputs
    and pass only the remaining tokens/mask to forward(..., prefix=prefix).
    The returned list contains a (K,V) tuple per layer, each [B,KV_heads,L,D].
    A one-item cache expands automatically. For several windows, repeat
    the first axis of each tensor to match the order of the candidate texts.
    """
    def __init__(self, model_dir, device="cuda", dtype=torch.bfloat16,
                 moe=True, ia3=True, checkpoint=True, balance_step=1e-3):
        super().__init__()
        base = (model_dir if isinstance(model_dir, LlamaModel) else
                LlamaModel.from_pretrained(str(model_dir), local_files_only=True,
                                           dtype=dtype, use_safetensors=True,
                                           attn_implementation="sdpa"))
        base.requires_grad_(False)
        base.to(dtype=dtype)
        self.embed = base.embed_tokens
        self.rope = base.rotary_emb
        # Compute RoPE frequencies in FP32, independently of the weight dtype.
        self.rope.inv_freq, _ = self.rope.rope_init_fn(base.config, self.embed.weight.device)
        self.norm = base.norm
        hidden = base.config.hidden_size
        self.layers = nn.ModuleList(_Layer(m, moe, ia3) for m in base.layers)
        self.proj = nn.Linear(24, hidden)
        self.pos = nn.Parameter(torch.randn(13, hidden) * 0.02)
        self.residual = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 128),
                                      nn.GELU(), nn.Linear(128, hidden))
        self.head = nn.Linear(hidden, 24)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)
        self.checkpoint, self.balance_step = checkpoint, balance_step
        self.to(device=device)

    def _run(self, x, valid, prefix=None, save_kv=False):
        n = x.size(1)
        prev = 0 if prefix is None else prefix[0][0].size(2)
        ix = torch.arange(n, device=x.device)
        if valid is None:
            positions = ix[None] + prev
        else:
            positions = valid.long().cumsum(-1) - 1 + prev
        cos, sin = self.rope(x, positions)
        attn = None
        if valid is not None or prev:
            allowed = torch.arange(n + prev, device=x.device)[None, :] <= (ix[:, None] + prev)
            attn = allowed[None, None]
            if valid is not None:
                attn = attn & F.pad(valid, (prev, 0), value=True)[:, None, None]
        cache = []
        for idx, block in enumerate(self.layers):
            # Freeze the bias used by this forward during checkpoint replay.
            bias = block.load_bias.detach().clone() if block.moe else None
            past = prefix[idx] if prefix is not None else None
            args = (x, cos, sin, attn, valid, bias, past, save_kv)
            if self.checkpoint and self.training and torch.is_grad_enabled():
                x, load, kv = recompute(block, *args, use_reentrant=False,
                                         preserve_rng_state=False)
            else:
                x, load, kv = block(*args)
            if load is not None:
                with torch.no_grad():
                    block.load_bias.add_((load.mean() - load).sign(), alpha=self.balance_step)
            if save_kv:
                cache.append(kv)
        return cache if save_kv else self.norm(x[:, -1]).float()

    @torch.no_grad()
    def encode_prefix(self, input_ids):
        if self.training or input_ids.ndim != 2 or input_ids.size(1) < 1:
            raise ValueError("encode_prefix requires eval() and unpadded [B,L] prefixes")
        return self._run(self.embed(input_ids), None, save_kv=True)

    def forward(self, input_ids, attention_mask, power, prefix=None):
        if prefix is not None and self.training:
            raise ValueError("Prefix reuse is for frozen inference only")
        if power.ndim != 2 or power.size(1) != 168 or len(power) != len(input_ids):
            raise ValueError("Expected a [B,168] power history for each text")
        with torch.autocast(device_type=power.device.type, enabled=False):
            patches = self.proj(power.float().unfold(-1, 24, 12)) + self.pos
            patches = patches + 0.02 * self.residual(patches)
        text = self.embed(input_ids)
        x = torch.cat([text, patches.to(text.dtype)], dim=1)
        valid = None if attention_mask is None else F.pad(attention_mask.bool(), (0, 13), value=True)
        last = self._run(x, valid, prefix)
        with torch.autocast(device_type=last.device.type, enabled=False):
            return self.head(last)

    def trainable_state(self):
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {n: v.detach().cpu().clone() for n, v in self.state_dict().items()
                if n in keep or n.endswith(".load_bias")}

    def load_trainable_state(self, state):
        expected = {n for n, p in self.named_parameters() if p.requires_grad}
        expected.update(n for n, _ in self.named_buffers() if n.endswith(".load_bias"))
        if set(state) != expected:
            raise ValueError("Mismatched forecaster configuration or incomplete adapter checkpoint")
        self.load_state_dict(state, strict=False)
        return self
