import time

from torch.multiprocessing import Pool
from tqdm import tqdm
import dgl
import random
from typing import List, Union, Tuple
import numba
from scipy.sparse import csr_matrix, coo_matrix
from torch_geometric.utils import coalesce
import torch
import scipy.sparse as sp
import numpy as np
from collections import deque
import torch.cuda as cuda

import collections


def normalize_features(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.0
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def normalize_adj(mx):
    """Row-column-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1 / 2).flatten()
    r_inv[np.isinf(r_inv)] = 0.0
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx).dot(r_mat_inv)
    return mx


def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)


def accuracy_batch(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def torch_sparse_tensor_to_sparse_mx(torch_sparse):
    """Convert a torch sparse tensor to a scipy sparse matrix."""

    m_index = torch_sparse._indices().numpy()
    row = m_index[0]
    col = m_index[1]
    data = torch_sparse._values().numpy()

    sp_matrix = sp.coo_matrix(
        (data, (row, col)), shape=(torch_sparse.size()[0], torch_sparse.size()[1])
    )

    return sp_matrix


def nor_matrix(adj, a_matrix):
    nor_matrix = torch.mul(adj, a_matrix)
    row_sum = torch.sum(nor_matrix, dim=1, keepdim=True)
    nor_matrix = nor_matrix / row_sum

    return nor_matrix


def add_multiple_supernodes_weight(adj, features, cluster_dict, num_supernodes):
    n = adj.size(0)
    degrees = torch.sparse.sum(adj, dim=1).to_dense()
    supernode_features = []
    for i in range(num_supernodes):
        cluster_node_ids = cluster_dict[i].ndata['_ID']
        cluster_degrees = degrees[cluster_node_ids]
        cluster_features = features[cluster_node_ids]

        total_degree = cluster_degrees.sum()
        if total_degree > 0:
            weighted_features = (cluster_features * cluster_degrees.view(-1, 1)).sum(
                dim=0
            ) / total_degree
        else:
            weighted_features = cluster_features.mean(dim=0)

        supernode_features.append(weighted_features)

    supernode_features_tensor = torch.stack(supernode_features)

    num_members_in_a_cluster = cluster_dict[0].ndata['_ID'].size(0)
    padded_indices = torch.cat(
        [
            torch.tensor(
                [cluster_dict[0].ndata['_ID'].tolist(), [n] * num_members_in_a_cluster]
            ),
            torch.tensor(
                [[n] * num_members_in_a_cluster, cluster_dict[0].ndata['_ID'].tolist()]
            ),
        ],
        dim=1,
    )
    padded_values = torch.cat(
        [torch.ones(num_members_in_a_cluster), torch.ones(num_members_in_a_cluster)]
    )

    for i in range(1, num_supernodes):
        num_members_in_a_cluster = cluster_dict[i].ndata['_ID'].size(0)
        padded_indices = torch.cat(
            [
                padded_indices,
                torch.tensor(
                    [
                        cluster_dict[i].ndata['_ID'].tolist(),
                        [n + i] * num_members_in_a_cluster,
                    ]
                ),
                torch.tensor(
                    [
                        [n + i] * num_members_in_a_cluster,
                        cluster_dict[i].ndata['_ID'].tolist(),
                    ]
                ),
            ],
            dim=1,
        )
        padded_values = torch.cat(
            [
                padded_values,
                torch.ones(num_members_in_a_cluster),
                torch.ones(num_members_in_a_cluster),
            ]
        )

    padded_indices = torch.cat([adj.coalesce().indices(), padded_indices], dim=1)
    padded_values = torch.cat([adj.coalesce().values(), padded_values])

    adj = torch.sparse_coo_tensor(
        indices=padded_indices,
        values=padded_values,
        size=(n + num_supernodes, n + num_supernodes),
    )

    if features.is_sparse:
        features = features.to_dense()
    features = torch.cat([features, supernode_features_tensor], dim=0)
    weight_value = 1.0 / num_supernodes
    weight_tensor = torch.full(
        (num_supernodes, 1),
        weight_value,
        device=supernode_features_tensor.device,
        dtype=supernode_features_tensor.dtype,
    )

    supernode_features_tensor = torch.cat(
        [supernode_features_tensor, weight_tensor], dim=1
    )

    return adj, features, supernode_features_tensor, degrees


def re_features_bfs_sampling_fullgraph(raw_adj_sp, adj, features, hops, K, device):
    print('Running Full Graph BFS Sampling ...')
    time1 = time.time()
    nodes_features = torch.empty(
        features.shape[0], K + 1 + hops, features.shape[1] + 1, dtype=features.dtype
    )

    raw_adj_sp = raw_adj_sp + sp.eye(raw_adj_sp.shape[0])
    row_sum = np.array(raw_adj_sp.sum(axis=1)).flatten()
    col_sum = np.array(raw_adj_sp.sum(axis=0)).flatten()

    D1 = sp.diags(np.power(row_sum, -0.5), format='csr')
    D2 = sp.diags(np.power(col_sum, -0.5), format='csr')
    norm_adj = D1.dot(raw_adj_sp).dot(D2)

    norm_adj = norm_adj.tocoo()
    indices = torch.LongTensor(np.vstack((norm_adj.row, norm_adj.col)))
    values = torch.FloatTensor(norm_adj.data)
    shape = torch.Size(norm_adj.shape)
    norm_adj_tensor = torch.sparse.FloatTensor(indices, values, shape).to(device)

    weight = sum(range(1, hops + 1))

    x = features.to(device)

    weight_val = hops / weight
    nodes_features[:, 0, :-1] = x.to("cpu")
    nodes_features[:, 0, -1] = weight_val

    for i in range(1, hops + 1):
        x = torch.sparse.mm(norm_adj_tensor, x)
        weight_val = (hops - i + 1) / weight
        nodes_features[:, i, :-1] = x.to("cpu")
        nodes_features[:, i, -1] = weight_val

    data_mem = cuda.memory_allocated(device)
    print(f"memory_allocated data_mem: {data_mem / (1024 ** 2):.2f} MB")
    data_mem = cuda.max_memory_allocated(device)
    print(f"max_memory_allocated data_mem: {data_mem / (1024 ** 2):.2f} MB")
    end_time = time.time()
    print("K_hop_time cost {}s".format(end_time - time1))

    adj_csr = raw_adj_sp.tocsr()
    n_nodes = raw_adj_sp.shape[0]
    adj_list = [[] for _ in range(n_nodes)]
    degrees = np.zeros(n_nodes, dtype=int)

    for i in range(n_nodes):
        neighbors = adj_csr[i].indices
        adj_list[i] = neighbors.tolist()
        degrees[i] = len(neighbors)

    all_sampled_neighbors = []
    all_sampled_weights = []

    for i in range(n_nodes):
        visited = set([i])
        queue = collections.deque([(i, 0)])  # (node, hop_count)
        sampled_neighbors = []
        sampled_weights = []

        while queue and len(sampled_neighbors) < K:
            current, hop_count = queue.popleft()

            neighbors = adj_list[current]
            neighbors_sorted = sorted(neighbors, key=lambda x: degrees[x])

            for neighbor in neighbors_sorted:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, hop_count + 1))

                    if len(sampled_neighbors) < K:
                        sampled_neighbors.append(neighbor)
                        sampled_weights.append(1.0 / (hop_count + 1))

        while len(sampled_neighbors) < K:
            sampled_neighbors.append(sampled_neighbors[-1] if sampled_neighbors else i)
            sampled_weights.append(0.0)

        all_sampled_neighbors.append(sampled_neighbors)
        all_sampled_weights.append(sampled_weights)

    for i in range(n_nodes):
        neighbor_indices = all_sampled_neighbors[i]
        neighbor_weights = torch.FloatTensor(all_sampled_weights[i])

        nodes_features[i, hops + 1 :, :-1] = features[neighbor_indices]
        nodes_features[i, hops + 1 :, -1] = neighbor_weights

    data_mem = cuda.memory_allocated(device)
    print(f"memory_allocated data_mem: {data_mem / (1024 ** 2):.2f} MB")
    data_mem = cuda.max_memory_allocated(device)
    print(f"max_memory_allocated data_mem: {data_mem / (1024 ** 2):.2f} MB")
    print("time cost {}s".format(time.time() - end_time))

    return nodes_features


def re_features_bfs_sampling_fullgraph_withoutdegree(
    raw_adj_sp, adj, features, hops, K, device
):
    print('Running Full Graph BFS Sampling ...')
    time1 = time.time()

    nodes_features = torch.empty(
        features.shape[0], K + 1 + hops, features.shape[1] + 1, dtype=features.dtype
    )

    raw_adj_sp = raw_adj_sp + sp.eye(raw_adj_sp.shape[0])
    row_sum = np.array(raw_adj_sp.sum(axis=1)).flatten()
    col_sum = np.array(raw_adj_sp.sum(axis=0)).flatten()

    D1 = sp.diags(np.power(row_sum, -0.5), format='csr')
    D2 = sp.diags(np.power(col_sum, -0.5), format='csr')
    norm_adj = D1.dot(raw_adj_sp).dot(D2)

    norm_adj = norm_adj.tocoo()
    indices = torch.LongTensor(np.vstack((norm_adj.row, norm_adj.col)))
    values = torch.FloatTensor(norm_adj.data)
    shape = torch.Size(norm_adj.shape)
    norm_adj_tensor = torch.sparse.FloatTensor(indices, values, shape).to(device)

    weight = sum(range(1, hops + 1))

    x = features.to(device)

    weight_val = hops / weight
    nodes_features[:, 0, :-1] = x.to("cpu")
    nodes_features[:, 0, -1] = weight_val

    for i in range(1, hops + 1):
        x = torch.sparse.mm(norm_adj_tensor, x)
        weight_val = (hops - i + 1) / weight
        nodes_features[:, i, :-1] = x.to("cpu")
        nodes_features[:, i, -1] = weight_val

    data_mem = cuda.memory_allocated(device)
    print(f"memory_allocated data_mem: {data_mem / (1024 ** 2):.2f} MB")
    data_mem = cuda.max_memory_allocated(device)
    print(f"max_memory_allocated data_mem: {data_mem / (1024 ** 2):.2f} MB")
    end_time = time.time()
    print("K_hop_time cost {}s".format(end_time - time1))

    adj_csr = raw_adj_sp.tocsr()
    n_nodes = raw_adj_sp.shape[0]
    adj_list = [[] for _ in range(n_nodes)]
    degrees = np.zeros(n_nodes, dtype=int)

    for i in range(n_nodes):
        neighbors = adj_csr[i].indices
        adj_list[i] = neighbors.tolist()
        degrees[i] = len(neighbors)

    all_sampled_neighbors = []
    all_sampled_weights = []

    for i in range(n_nodes):
        visited = set([i])
        queue = collections.deque([(i, 0)])  # (node, hop_count)
        sampled_neighbors = []
        sampled_weights = []

        while queue and len(sampled_neighbors) < K:
            current, hop_count = queue.popleft()

            neighbors = adj_list[current]
            neighbors_sorted = sorted(neighbors, key=lambda x: degrees[x])

            for neighbor in neighbors:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, hop_count + 1))

                    if len(sampled_neighbors) < K:
                        sampled_neighbors.append(neighbor)
                        sampled_weights.append(1.0 / (hop_count + 1))

        # 如果采样不足K个，用最后一个节点填充
        while len(sampled_neighbors) < K:
            sampled_neighbors.append(sampled_neighbors[-1] if sampled_neighbors else i)
            sampled_weights.append(0.0)

        all_sampled_neighbors.append(sampled_neighbors)
        all_sampled_weights.append(sampled_weights)

    for i in range(n_nodes):
        neighbor_indices = all_sampled_neighbors[i]
        neighbor_weights = torch.FloatTensor(all_sampled_weights[i])

        nodes_features[i, hops + 1 :, :-1] = features[neighbor_indices]
        nodes_features[i, hops + 1 :, -1] = neighbor_weights

    data_mem = cuda.memory_allocated(device)
    print(f"memory_allocated data_mem: {data_mem / (1024 ** 2):.2f} MB")
    data_mem = cuda.max_memory_allocated(device)
    print(f"max_memory_allocated data_mem: {data_mem / (1024 ** 2):.2f} MB")
    print("time cost {}s".format(time.time() - end_time))

    return nodes_features


def re_features_push_content_weight(
    original_adj, features, K, num_labels, labelcluster_to_nodes, degrees
):
    n = original_adj.size(0)
    supernode_features = []
    for i in range(num_labels):
        cluster_nodes = labelcluster_to_nodes[i]

        if len(cluster_nodes) == 0:
            supernode_features.append(torch.zeros(features.size(1)))
            continue

        cluster_degrees = degrees[cluster_nodes]
        cluster_features = features[cluster_nodes]

        total_degree = cluster_degrees.sum()
        if total_degree > 0:
            weighted_features = (cluster_features * cluster_degrees.view(-1, 1)).sum(
                dim=0
            ) / total_degree
        else:
            weighted_features = cluster_features.mean(dim=0)

        supernode_features.append(weighted_features)
    content_feature = torch.stack(supernode_features)

    weight_value = 1.0 / num_labels
    weight_tensor = torch.full(
        (num_labels, 1),
        weight_value,
        device=content_feature.device,
        dtype=content_feature.dtype,
    )

    supernode_features_tensor = torch.cat([content_feature, weight_tensor], dim=1)
    return supernode_features_tensor
