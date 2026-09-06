import os

import torch
import math
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns


def init_params(module, n_layers):
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02 / math.sqrt(n_layers))
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)


def gelu(x):
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


class CrossAttentionLayer(nn.Module):
    def __init__(
        self, hidden_size, ffn_size, dropout_rate, attention_dropout_rate, num_heads
    ):
        super(CrossAttentionLayer, self).__init__()
        self.cross_attention_norm = nn.LayerNorm(hidden_size)
        self.cross_attention = MultiHeadAttention(
            hidden_size, attention_dropout_rate, num_heads
        )

        self.ffn = FeedForwardNetwork(hidden_size, ffn_size, dropout_rate)
        self.ffn_norm = nn.LayerNorm(hidden_size)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, context, attn_bias=None):
        # x: query (e.g., node_t)
        # context: key and value (e.g., super_struct_tensor or super_content_tensor)
        x = self.cross_attention_norm(x)
        x = x + self.dropout(self.cross_attention(x, context, context, attn_bias))

        x = self.ffn_norm(x)
        x = x + self.dropout(self.ffn(x))

        return x


##
class super_TransformerModel_cross(nn.Module):
    def __init__(
        self,
        token_length,
        number_nerb,
        K_hop,
        n_class,
        input_dim,
        n_layers=1,
        num_heads=8,
        hidden_dim=64,
        ffn_dim=64,
        dropout_rate=0.0,
        attention_dropout_rate=0.1,
    ):
        super().__init__()

        self.seq_len = token_length + 1
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.ffn_dim = 2 * hidden_dim
        self.num_heads = num_heads

        self.n_layers = n_layers
        self.n_class = n_class

        self.dropout_rate = dropout_rate
        self.attention_dropout_rate = attention_dropout_rate

        self.att_embeddings_nope = nn.Linear(self.input_dim, self.hidden_dim)

        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.layers_struct = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.layers_content = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.layers_k_hop = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.top_layers = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )

        self.cross_attention_struct = nn.ModuleList(
            [
                CrossAttentionLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(1)
            ]
        )

        self.cross_attention_content = nn.ModuleList(
            [
                CrossAttentionLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(1)
            ]
        )

        self.poly_ln = nn.LayerNorm(hidden_dim)
        self.final_ln = nn.LayerNorm(hidden_dim)
        self.poly_fusion = AttentionFusion(hidden_dim)
        self.ln_neighbor = nn.LayerNorm(hidden_dim)
        self.ln_struct = nn.LayerNorm(hidden_dim)
        self.ln_content = nn.LayerNorm(hidden_dim)
        self.ln_k_hop = nn.LayerNorm(hidden_dim)
        self.final_ln = nn.LayerNorm(hidden_dim)

        self.out_proj = nn.Linear(self.hidden_dim, int(self.hidden_dim / 2))

        self.attn_layer = nn.Linear(2 * self.hidden_dim, 1)

        self.Linear1 = nn.Linear(int(self.hidden_dim / 2), self.n_class)

        self.scaling = nn.Parameter(torch.ones(1) * 0.5)

        self.apply(lambda module: init_params(module, n_layers=n_layers))

        self.number_nerb = number_nerb
        self.K_hop = K_hop

    # def forward(self, batched_data, num_labels, n, epoch):
    def forward(self, batched_data, num_labels, epoch):
        tensor = self.att_embeddings_nope(batched_data)
        split_tensor = torch.split(
            tensor,
            [
                1,
                self.K_hop,
                self.number_nerb,
                self.seq_len - self.K_hop - 1 - self.number_nerb - self.n_class,
                self.n_class,
            ],
            dim=1,
        )  # 分割序列

        node_t = split_tensor[0]
        k_hop_tensor = split_tensor[1]
        neighbor_tensor = split_tensor[2]
        super_struct_tensor = split_tensor[3]
        super_content_tensor = split_tensor[4]

        for enc_layer in self.layers_struct:
            if super_struct_tensor.size(0) > 1:
                first_sample = super_struct_tensor[0:1]
                if torch.allclose(
                    super_struct_tensor,
                    first_sample.repeat(super_struct_tensor.size(0), 1, 1),
                ):

                    processed_single = enc_layer(first_sample)
                    super_struct_tensor = processed_single.repeat(
                        super_struct_tensor.size(0), 1, 1
                    )
                else:
                    super_struct_tensor = enc_layer(super_struct_tensor)
            else:
                super_struct_tensor = enc_layer(super_struct_tensor)

        for enc_layer in self.layers_content:
            if super_content_tensor.size(0) > 1:
                first_sample = super_content_tensor[0:1]
                if torch.allclose(
                    super_content_tensor,
                    first_sample.repeat(super_content_tensor.size(0), 1, 1),
                ):
                    processed_single = enc_layer(first_sample)
                    super_content_tensor = processed_single.repeat(
                        super_content_tensor.size(0), 1, 1
                    )
                else:
                    super_content_tensor = enc_layer(super_content_tensor)
            else:
                super_content_tensor = enc_layer(super_content_tensor)

        struct_output = node_t
        for cross_layer in self.cross_attention_struct:
            struct_output = cross_layer(struct_output, super_struct_tensor)
        content_output = node_t
        for cross_layer in self.cross_attention_content:
            content_output = cross_layer(content_output, super_content_tensor)

        tensor = torch.cat((node_t, neighbor_tensor), dim=1)
        tensor_k_hop = torch.cat((node_t, k_hop_tensor), dim=1)
        tensor_struct = torch.cat((struct_output, super_struct_tensor), dim=1)
        tensor_content = torch.cat((content_output, super_content_tensor), dim=1)

        for enc_layer in self.layers:
            tensor = enc_layer(tensor)
        for enc_layer in self.layers_k_hop:
            tensor_k_hop = enc_layer(tensor_k_hop)

        tensor = self.ln_neighbor(tensor)
        tensor_struct = self.ln_struct(tensor_struct)
        tensor_content = self.ln_content(tensor_content)
        tensor_k_hop = self.ln_k_hop(tensor_k_hop)

        node_rep = tensor_content

        split_tensor1 = torch.split(tensor, [1, self.number_nerb], dim=1)
        split_tensor2 = torch.split(tensor_k_hop, [1, self.K_hop], dim=1)
        split_tensor3 = torch.split(
            tensor_struct,
            [1, self.seq_len - self.K_hop - 1 - self.number_nerb - self.n_class],
            dim=1,
        )
        split_tensor4 = torch.split(tensor_content, [1, self.n_class], dim=1)

        node_poly = torch.cat(
            (split_tensor1[0], split_tensor2[0], split_tensor3[0], split_tensor4[0]),
            dim=1,
        )
        for enc_layer in self.top_layers:
            node_poly = enc_layer(node_poly)

        node_poly = self.poly_ln(node_poly)
        node_poly = self.poly_fusion(node_poly)

        if self.seq_len - self.K_hop - 1 - self.number_nerb - self.n_class > 2:
            tensor = torch.cat((node_poly, split_tensor1[1], split_tensor2[1]), dim=1)
            output = self.final_ln(tensor)
            target = (
                output[:, 0, :].unsqueeze(1).repeat(1, self.K_hop + self.number_nerb, 1)
            )
            split_tensor = torch.split(
                output, [1, self.K_hop + self.number_nerb], dim=1
            )
        else:
            tensor = torch.cat(
                (
                    node_poly,
                    split_tensor1[1],
                    split_tensor2[1],
                    split_tensor3[1],
                    split_tensor4[1],
                ),
                dim=1,
            )
            output = self.final_ln(tensor)
            target = output[:, 0, :].unsqueeze(1).repeat(1, self.seq_len - 1, 1)
            split_tensor = torch.split(output, [1, self.seq_len - 1], dim=1)

        node_tensor = split_tensor[0]
        neighbor_tensor = split_tensor[1]

        layer_atten = self.attn_layer(torch.cat((target, neighbor_tensor), dim=2))

        layer_atten = F.softmax(layer_atten, dim=1)
        neighbor_tensor = neighbor_tensor * layer_atten

        neighbor_tensor = torch.sum(neighbor_tensor, dim=1, keepdim=True)
        node_representation = (node_tensor + neighbor_tensor).squeeze()

        output = self.Linear1(torch.relu(self.out_proj(node_representation)))
        if output.dim() <= 1:
            output = output.unsqueeze(0)  # [10] → [1, 10]
        return torch.log_softmax(output, dim=1), node_rep


class super_TransformerModel_dynamic(nn.Module):
    def __init__(
        self,
        token_length,
        number_nerb,
        K_hop,
        n_class,
        input_dim,
        n_layers=1,
        num_heads=8,
        hidden_dim=64,
        ffn_dim=64,
        dropout_rate=0.0,
        attention_dropout_rate=0.1,
        convergence_patience=2,
    ):
        super().__init__()

        self.seq_len = token_length + 1
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.ffn_dim = 2 * hidden_dim
        self.num_heads = num_heads

        self.n_layers = n_layers
        self.n_class = n_class

        self.dropout_rate = dropout_rate
        self.attention_dropout_rate = attention_dropout_rate

        self.att_embeddings_nope = nn.Linear(self.input_dim, self.hidden_dim)

        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.layers_struct = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.layers_content = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.layers_k_hop = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.top_layers = nn.ModuleList(
            [
                EncoderLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.cross_attention_struct = nn.ModuleList(
            [
                CrossAttentionLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(1)
            ]
        )

        self.cross_attention_content = nn.ModuleList(
            [
                CrossAttentionLayer(
                    self.hidden_dim,
                    self.ffn_dim,
                    self.dropout_rate,
                    self.attention_dropout_rate,
                    self.num_heads,
                )
                for _ in range(1)
            ]
        )

        self.poly_ln = nn.LayerNorm(hidden_dim)
        self.poly_fusion = AttentionFusion(hidden_dim)
        self.ln_neighbor = nn.LayerNorm(hidden_dim)
        self.ln_struct = nn.LayerNorm(hidden_dim)
        self.ln_content = nn.LayerNorm(hidden_dim)
        self.ln_k_hop = nn.LayerNorm(hidden_dim)
        self.final_ln = nn.LayerNorm(hidden_dim)

        self.out_proj = nn.Linear(self.hidden_dim, int(self.hidden_dim / 2))

        self.attn_layer = nn.Linear(2 * self.hidden_dim, 1)

        self.Linear1 = nn.Linear(int(self.hidden_dim / 2), self.n_class)

        self.apply(lambda module: init_params(module, n_layers=n_layers))

        self.number_nerb = number_nerb
        self.K_hop = K_hop

        self.sampling_Wq = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.sampling_Wk = nn.Linear(hidden_dim, hidden_dim, bias=True)

        for param in self.sampling_Wq.parameters():
            param.requires_grad = False
        for param in self.sampling_Wk.parameters():
            param.requires_grad = False

        self.sampling_fixed = False
        self.best_val_acc = 0.0
        self.best_train_loss = float('inf')
        self.patience_counter = 0
        self.convergence_patience = convergence_patience
        self.epoch = -1

    def update_convergence_status(self, val_acc, epoch, train_loss=None):
        if self.sampling_fixed:
            return True
        if val_acc > self.best_val_acc + 0.01:
            self.best_val_acc = val_acc
            self.patience_counter = 0
            print(f"new best validation accuracy: {val_acc:.4f}")
        else:
            self.patience_counter += 1
            print(
                f"Validation accuracy did not improve, patience count: {self.patience_counter}/{self.convergence_patience}"
            )

        # 可选：更新最佳训练损失
        if train_loss is not None and train_loss < self.best_train_loss:
            self.best_train_loss = train_loss

        if (
            self.patience_counter >= self.convergence_patience
            and not self.sampling_fixed
            and epoch > 10
        ):
            self.sampling_fixed = True
            print(
                f"The model has converged, and the sampler parameters are fixed (best validation accuracy: {self.best_val_acc:.4f})"
            )
            return True
        return False

    def fine_sampling(self, tensor, epoch):
        batch_size, seq_len, hidden_dim = tensor.shape
        if (
            (self.sampling_fixed == False)
            and epoch % 2 == 0
            and epoch >= 4
            and hasattr(self.layers[0], 'self_attention')
            and self.epoch != epoch
        ):
            self.epoch = epoch
            first_layer = self.layers[0]
            if hasattr(first_layer.self_attention, 'linear_q'):
                self.sampling_Wq.weight.data = (
                    first_layer.self_attention.linear_q.weight.data.clone()
                )
                self.sampling_Wq.bias.data = (
                    first_layer.self_attention.linear_q.bias.data.clone()
                )
                print(f"Epoch {epoch}: Update Sampler Q param")
            if hasattr(first_layer.self_attention, 'linear_k'):
                self.sampling_Wk.weight.data = (
                    first_layer.self_attention.linear_k.weight.data.clone()
                )
                self.sampling_Wk.bias.data = (
                    first_layer.self_attention.linear_k.bias.data.clone()
                )

        with torch.no_grad():
            target_node = tensor[:, 0:1, :]  # [batch_size, 1, hidden_dim]
            neighbor_nodes = tensor[:, 1:, :]  # [batch_size, seq_len-1, hidden_dim]

            if epoch <= 3:
                Q_target = target_node
                K_neighbors = neighbor_nodes
            else:
                Q_target = self.sampling_Wq(target_node)  # [batch_size, 1, hidden_dim]
                K_neighbors = self.sampling_Wk(
                    neighbor_nodes
                )  # [batch_size, seq_len-1, hidden_dim]

            attention_scores = torch.matmul(
                Q_target, K_neighbors.transpose(1, 2)
            )  # [batch_size, 1, seq_len-1]
            attention_scores = attention_scores / (hidden_dim**0.5)

            attention_weights = F.softmax(
                attention_scores, dim=2
            )  # [batch_size, 1, seq_len-1]
            attention_weights = attention_weights.squeeze(1)  # [batch_size, seq_len-1]

            num_neighbors = seq_len - 1
            num_to_sample = max(1, num_neighbors // 2)

            if self.training:
                _, topk_indices = torch.topk(attention_weights, k=num_to_sample, dim=-1)
            else:
                _, topk_indices = torch.topk(attention_weights, k=num_to_sample, dim=-1)

        batch_indices = (
            torch.arange(batch_size)
            .unsqueeze(1)
            .expand(-1, num_to_sample)
            .to(tensor.device)
        )

        neighbor_indices = topk_indices + 1

        sampled_neighbors = tensor[
            batch_indices, neighbor_indices, :
        ]  # [batch_size, num_to_sample, hidden_dim]

        target_nodes = tensor[:, 0:1, :]  # [batch_size, 1, hidden_dim]
        sampled_tensor = torch.cat(
            [target_nodes, sampled_neighbors], dim=1
        )  # [batch_size, 1+num_to_sample, hidden_dim]

        return sampled_tensor

    def forward(self, batched_data, num_labels, epoch):
        tensor = self.att_embeddings_nope(batched_data)
        split_tensor = torch.split(
            tensor,
            [
                1,
                self.K_hop,
                self.number_nerb,
                self.seq_len - self.K_hop - 1 - self.number_nerb - self.n_class,
                self.n_class,
            ],
            dim=1,
        )

        node_t = split_tensor[0]
        k_hop_tensor = split_tensor[1]
        neighbor_tensor = split_tensor[2]
        super_struct_tensor = split_tensor[3]
        super_content_tensor = split_tensor[4]

        for enc_layer in self.layers_struct:
            if super_struct_tensor.size(0) > 1:
                first_sample = super_struct_tensor[0:1]
                if torch.allclose(
                    super_struct_tensor,
                    first_sample.repeat(super_struct_tensor.size(0), 1, 1),
                ):
                    processed_single = enc_layer(first_sample)
                    super_struct_tensor = processed_single.repeat(
                        super_struct_tensor.size(0), 1, 1
                    )
                else:
                    super_struct_tensor = enc_layer(super_struct_tensor)
            else:
                super_struct_tensor = enc_layer(super_struct_tensor)

        for enc_layer in self.layers_content:
            if super_content_tensor.size(0) > 1:
                first_sample = super_content_tensor[0:1]
                if torch.allclose(
                    super_content_tensor,
                    first_sample.repeat(super_content_tensor.size(0), 1, 1),
                ):
                    processed_single = enc_layer(first_sample)
                    super_content_tensor = processed_single.repeat(
                        super_content_tensor.size(0), 1, 1
                    )
                else:
                    super_content_tensor = enc_layer(super_content_tensor)
            else:
                super_content_tensor = enc_layer(super_content_tensor)

        struct_output = node_t
        for cross_layer in self.cross_attention_struct:
            struct_output = cross_layer(struct_output, super_struct_tensor)
        content_output = node_t
        for cross_layer in self.cross_attention_content:
            content_output = cross_layer(content_output, super_content_tensor)

        tensor = torch.cat((node_t, neighbor_tensor), dim=1)
        tensor_k_hop = torch.cat((node_t, k_hop_tensor), dim=1)
        tensor_struct = torch.cat((struct_output, super_struct_tensor), dim=1)
        tensor_content = torch.cat((content_output, super_content_tensor), dim=1)
        # transformer encoder

        if tensor.size(1) > 2:
            tensor_sampled = self.fine_sampling(tensor, epoch)
        else:
            tensor_sampled = tensor

        for enc_layer in self.layers:
            tensor_sampled = enc_layer(tensor_sampled)
        for enc_layer in self.layers_k_hop:
            tensor_k_hop = enc_layer(tensor_k_hop)

        tensor = self.ln_neighbor(tensor_sampled)
        tensor_struct = self.ln_struct(tensor_struct)
        tensor_content = self.ln_content(tensor_content)
        tensor_k_hop = self.ln_k_hop(tensor_k_hop)

        node_rep = tensor_content

        sampled_seq_len = tensor_sampled.size(1)

        split_tensor1 = torch.split(tensor, [1, sampled_seq_len - 1], dim=1)
        split_tensor2 = torch.split(tensor_k_hop, [1, self.K_hop], dim=1)
        split_tensor3 = torch.split(
            tensor_struct,
            [1, self.seq_len - self.K_hop - 1 - self.number_nerb - self.n_class],
            dim=1,
        )
        split_tensor4 = torch.split(tensor_content, [1, self.n_class], dim=1)

        node_poly = torch.cat(
            (split_tensor1[0], split_tensor2[0], split_tensor3[0], split_tensor4[0]),
            dim=1,
        )
        for enc_layer in self.top_layers:
            node_poly = enc_layer(node_poly)

        node_poly = self.poly_ln(node_poly)
        node_poly = self.poly_fusion(node_poly)

        current_neighbor_count = sampled_seq_len - 1

        if self.seq_len - self.K_hop - 1 - self.number_nerb - self.n_class > 2:
            tensor = torch.cat((node_poly, split_tensor1[1], split_tensor2[1]), dim=1)
            output = self.final_ln(tensor)
            target = (
                output[:, 0, :]
                .unsqueeze(1)
                .repeat(1, self.K_hop + current_neighbor_count, 1)
            )
            split_tensor = torch.split(
                output, [1, self.K_hop + current_neighbor_count], dim=1
            )
        else:
            tensor = torch.cat(
                (
                    node_poly,
                    split_tensor1[1],
                    split_tensor2[1],
                    split_tensor3[1],
                    split_tensor4[1],
                ),
                dim=1,
            )
            output = self.final_ln(tensor)
            total_neighbors = (
                current_neighbor_count
                + self.K_hop
                + (self.seq_len - self.K_hop - 1 - self.number_nerb - self.n_class)
                + self.n_class
            )
            target = (
                output[:, 0, :].unsqueeze(1).repeat(1, total_neighbors, 1)
            )  # 目标节点
            split_tensor = torch.split(output, [1, total_neighbors], dim=1)

        node_tensor = split_tensor[0]
        neighbor_tensor = split_tensor[1]

        layer_atten = self.attn_layer(torch.cat((target, neighbor_tensor), dim=2))

        layer_atten = F.softmax(layer_atten, dim=1)
        neighbor_tensor = neighbor_tensor * layer_atten

        neighbor_tensor = torch.sum(neighbor_tensor, dim=1, keepdim=True)
        node_representation = (node_tensor + neighbor_tensor).squeeze()

        output = self.Linear1(torch.relu(self.out_proj(node_representation)))
        if output.dim() <= 1:
            output = output.unsqueeze(0)  # [10] → [1, 10]
        return torch.log_softmax(output, dim=1), node_rep


class FeedForwardNetwork(nn.Module):
    def __init__(self, hidden_size, ffn_size, dropout_rate):
        super(FeedForwardNetwork, self).__init__()

        self.layer1 = nn.Linear(hidden_size, ffn_size)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(ffn_size, hidden_size)

    def forward(self, x):
        x = self.layer1(x)
        x = self.gelu(x)
        x = self.layer2(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, attention_dropout_rate, num_heads):
        super(MultiHeadAttention, self).__init__()

        self.num_heads = num_heads

        self.att_size = att_size = hidden_size // num_heads
        self.scale = att_size**-0.5

        self.linear_q = nn.Linear(hidden_size, num_heads * att_size)
        self.linear_k = nn.Linear(hidden_size, num_heads * att_size)
        self.linear_v = nn.Linear(hidden_size, num_heads * att_size)
        self.att_dropout = nn.Dropout(attention_dropout_rate)

        self.output_layer = nn.Linear(num_heads * att_size, hidden_size)

    def forward(self, q, k, v, attn_bias=None):
        orig_q_size = q.size()

        d_k = self.att_size
        d_v = self.att_size
        batch_size = q.size(0)

        # head_i = Attention(Q(W^Q)_i, K(W^K)_i, V(W^V)_i)
        q = self.linear_q(q).view(batch_size, -1, self.num_heads, d_k)
        k = self.linear_k(k).view(batch_size, -1, self.num_heads, d_k)
        v = self.linear_v(v).view(batch_size, -1, self.num_heads, d_v)

        q = q.transpose(1, 2)  # [b, h, q_len, d_k]
        v = v.transpose(1, 2)  # [b, h, v_len, d_v]
        k = k.transpose(1, 2).transpose(2, 3)  # [b, h, d_k, k_len]

        # Scaled Dot-Product Attention.
        # Attention(Q, K, V) = softmax((QK^T)/sqrt(d_k))V
        q = q * self.scale
        x = torch.matmul(q, k)  # [b, h, q_len, k_len]
        if attn_bias is not None:
            x = x + attn_bias

        x = torch.softmax(x, dim=3)
        x = self.att_dropout(x)
        x = x.matmul(v)  # [b, h, q_len, attn]

        x = x.transpose(1, 2).contiguous()  # [b, q_len, h, attn]
        x = x.view(batch_size, -1, self.num_heads * d_v)

        x = self.output_layer(x)

        assert x.size() == orig_q_size
        return x


class MultiHeadAttention_sc(nn.Module):
    def __init__(self, hidden_size, attention_dropout_rate, num_heads):
        super(MultiHeadAttention_sc, self).__init__()

        self.num_heads = num_heads

        self.att_size = att_size = hidden_size // num_heads
        self.scale = att_size**-0.5

        self.linear_q = nn.Linear(hidden_size, num_heads * att_size)
        self.linear_k = nn.Linear(hidden_size, num_heads * att_size)
        self.linear_v = nn.Linear(hidden_size, num_heads * att_size)
        self.att_dropout = nn.Dropout(attention_dropout_rate)

        self.output_layer = nn.Linear(num_heads * att_size, hidden_size)

    def forward(self, q, k, v, attn_bias=None):
        orig_q_size = q.size()

        d_k = self.att_size
        d_v = self.att_size
        batch_size = q.size(0)

        # head_i = Attention(Q(W^Q)_i, K(W^K)_i, V(W^V)_i)
        q = self.linear_q(q).view(batch_size, -1, self.num_heads, d_k)
        k = self.linear_k(k).view(batch_size, -1, self.num_heads, d_k)
        v = self.linear_v(v).view(batch_size, -1, self.num_heads, d_v)

        q = q.transpose(1, 2)  # [b, h, q_len, d_k]
        v = v.transpose(1, 2)  # [b, h, v_len, d_v]
        k = k.transpose(1, 2).transpose(2, 3)  # [b, h, d_k, k_len]

        # Scaled Dot-Product Attention.
        # Attention(Q, K, V) = softmax((QK^T)/sqrt(d_k))V
        q = q * self.scale
        x = torch.matmul(q, k)  # [b, h, q_len, k_len]
        if attn_bias is not None:
            x = x + attn_bias

        x = torch.softmax(x, dim=3)
        ###
        z = x
        ###
        x = self.att_dropout(x)
        x = x.matmul(v)  # [b, h, q_len, attn]

        x = x.transpose(1, 2).contiguous()  # [b, q_len, h, attn]
        x = x.view(batch_size, -1, self.num_heads * d_v)

        x = self.output_layer(x)

        assert x.size() == orig_q_size
        return x, z


class EncoderLayer(nn.Module):
    def __init__(
        self, hidden_size, ffn_size, dropout_rate, attention_dropout_rate, num_heads
    ):
        super(EncoderLayer, self).__init__()

        self.self_attention_norm = nn.LayerNorm(hidden_size)
        self.self_attention = MultiHeadAttention(
            hidden_size, attention_dropout_rate, num_heads
        )
        self.self_attention_dropout = nn.Dropout(dropout_rate)

        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = FeedForwardNetwork(hidden_size, ffn_size, dropout_rate)
        self.ffn_dropout = nn.Dropout(dropout_rate)

    def forward(self, x, attn_bias=None):
        y = self.self_attention_norm(x)
        y = self.self_attention(y, y, y, attn_bias)
        y = self.self_attention_dropout(y)
        x = x + y

        y = self.ffn_norm(x)
        y = self.ffn(y)
        y = self.ffn_dropout(y)
        x = x + y
        return x


class EncoderLayer_sc(nn.Module):
    def __init__(
        self, hidden_size, ffn_size, dropout_rate, attention_dropout_rate, num_heads
    ):
        super(EncoderLayer_sc, self).__init__()

        self.self_attention_norm = nn.LayerNorm(hidden_size)
        self.self_attention = MultiHeadAttention_sc(
            hidden_size, attention_dropout_rate, num_heads
        )
        self.self_attention_dropout = nn.Dropout(dropout_rate)

        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = FeedForwardNetwork(hidden_size, ffn_size, dropout_rate)
        self.ffn_dropout = nn.Dropout(dropout_rate)

    def forward(self, x, attn_bias=None):
        y = self.self_attention_norm(x)
        y, sc = self.self_attention(y, y, y, attn_bias)
        y = self.self_attention_dropout(y)
        x = x + y

        y = self.ffn_norm(x)
        y = self.ffn(y)
        y = self.ffn_dropout(y)
        x = x + y
        return x, sc


class AttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.energy = nn.Linear(dim, 1)

    def forward(self, node_poly):
        scores = self.energy(torch.tanh(self.query(node_poly)))
        weights = torch.softmax(scores, dim=1)
        return (node_poly * weights).sum(dim=1, keepdim=True)
