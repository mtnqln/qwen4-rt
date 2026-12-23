import torch
import torch.nn.functional as F
from torch import nn


def sparse_moe_block(x: torch.Tensor, weights: dict, P: str, config):
    # x is [Batch, seq_len, hidden]
    shape = x.shape
    x = x.reshape(-1, shape[-1])

    num_experts = config.num_experts

    # Shared expert
    shared_expert_output = moe_shared_expert(
        x,
        weights[P+"shared_expert.down_proj.weight"],
        weights[P+"shared_expert.up_proj.weight"],
        weights[P+"shared_expert.gate_proj.weight"],
    )

    # Router
    routing_weight, selected_routers = moe_experts_router(
        x,
        weight=weights[P+"gate.weight"],
        top_k=config.num_experts_per_tok,
        norm_topk_prob=config.norm_topk_prob,
    )

    # [num_experts, intermediate_size, hidden]
    experts_gate_proj = torch.stack([
        weights[P+f"experts.{e}.gate_proj.weight"] for e in range(num_experts)
    ])
    experts_up_proj = torch.stack([
        weights[P+f"experts.{e}.up_proj.weight"] for e in range(num_experts)
    ])

    # [num_experts, hidden, intermediate_size]
    experts_down_proj = torch.stack([
        weights[P+f"experts.{e}.down_proj.weight"] for e in range(num_experts)
    ])

    # [num_experts, 2 * intermediate_size, hidden]
    experts_gate_up_proj = torch.cat(
        [experts_gate_proj, experts_up_proj], dim=1
    )

    # Routed experts
    output = moe_experts(
        inputs=x,
        gate_up_proj=experts_gate_up_proj,
        down_proj=experts_down_proj,
        top_k_weights=routing_weight,
        top_k_index=selected_routers,
        num_experts=num_experts,
    )

    # Shared expert gating
    shared_expert_output = shared_expert_gate(
        x,
        weights[P+"shared_expert_gate.weight"],
        shared_expert_output,
    )

    output = output + shared_expert_output
    return output.reshape(shape)


def moe_shared_expert(x:torch.Tensor,down_proj:torch.Tensor,up_proj:torch.Tensor,gate_proj:torch.Tensor):

    return F.linear(F.silu(F.linear(x, gate_proj)) * F.linear(x, up_proj), down_proj)

def moe_experts_router(x:torch.Tensor,weight:torch.Tensor, top_k:int, norm_topk_prob:bool):

    router_logits = F.linear(x,weight)
    router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)

    router_top_value, router_indices = torch.topk(router_probs, top_k, dim=-1)  # (seq_len, top_k)
    if norm_topk_prob:
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)

    router_top_value = router_top_value.to(router_logits.dtype)
    router_scores = router_top_value
    return router_scores, router_indices

def moe_experts(inputs:torch.Tensor, gate_up_proj:torch.Tensor, down_proj:torch.Tensor, top_k_weights, top_k_index:torch.Tensor, num_experts:int):
    output = torch.zeros_like(inputs)
    with torch.no_grad():
          expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=num_experts + 1)
          expert_mask = expert_mask.permute(2, 1, 0)
          expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = inputs[token_idx]
        gate, up = nn.functional.linear(current_state, gate_up_proj[expert_idx]).chunk(2, dim=-1)
        logits = F.silu(gate) * up
        logits = nn.functional.linear(logits, down_proj[expert_idx])
        logits = logits * top_k_weights[token_idx, top_k_pos, None]
        output.index_add_(0, token_idx, logits.to(inputs.dtype))

    return output

def shared_expert_gate(inputs:torch.Tensor,gate_w:torch.Tensor,shared_expert_output:torch.Tensor):
    return F.sigmoid(F.linear(inputs, gate_w)) * shared_expert_output
