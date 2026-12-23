import torch
import torch.nn.functional as F
from torch import nn


class SparseMoeBlock:
    def __init__(self, weights:dict, p:str, config):
        self.weights = weights
        self.config = config
        self.num_experts:int = config.num_experts

        self.expert_gate = weights[p+"gate.weight"]
        self.shared_expert_up_proj = weights[p+"shared_expert.up_proj.weight"]
        self.shared_expert_down_proj = weights[p+"shared_expert.down_proj.weight"]
        self.shared_expert_gate_proj = weights[p+"shared_expert.gate_proj.weight"]
        self.shared_expert_gate = weights[p+"shared_expert_gate.weight"]

        self.experts_gate_proj = torch.stack([weights[p+f"experts.{e}.gate_proj.weight"] for e in range(self.num_experts)])
        self.experts_up_proj = torch.stack([weights[p+f"experts.{e}.up_proj.weight"] for e in range(self.num_experts)])
        self.experts_down_proj = torch.stack([weights[p+f"experts.{e}.down_proj.weight"] for e in range(self.num_experts)])
        self.experts_gate_up_proj = torch.cat([self.experts_gate_proj, self.experts_up_proj], dim=1)

    def forward(self, inputs):

        shape = inputs.shape
        inputs = inputs.reshape(-1, shape[-1])      # [1, 16, 2048] -> [16, 2048]

        shared_expert_output = moe_shared_expert(inputs, self.shared_expert_down_proj, self.shared_expert_up_proj, self.shared_expert_gate_proj)

        routing_weight, selected_routers = moe_experts_router(inputs,weight=self.expert_gate, top_k=self.config.num_experts_per_tok, norm_topk_prob=self.config.norm_topk_prob)

        x = moe_experts(inputs=inputs,
            gate_up_proj=self.experts_gate_up_proj,
            down_proj=self.experts_down_proj,
            top_k_weights=routing_weight,
            top_k_index=selected_routers,
            num_experts=self.num_experts)

        shared_expert_output = shared_expert_gate(inputs, self.shared_expert_gate, shared_expert_output)
        x  = x + shared_expert_output
        x = x.reshape(shape)
        return x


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
