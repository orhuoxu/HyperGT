import os

from data import get_dataset, get_large_dataset, get_hetero_dataset, label_cluster

import time
import utils
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from early_stop import EarlyStopping, Stop_args
from model_contrast import super_TransformerModel_dynamic, super_TransformerModel_cross
from lr import PolynomialDecayLR
import torch.utils.data as Data
import argparse
import torch.cuda as cuda
import torch.nn as nn


def parse_args():
    """
    Generate a parameters parser.
    """
    # parse parameters
    parser = argparse.ArgumentParser()

    # main parameters
    parser.add_argument('--name', type=str, default=None)
    parser.add_argument('--dataset', type=str, default='pubmed', help='name of dataset')
    parser.add_argument('--device', type=int, default=1, help='Device cuda id')
    parser.add_argument('--seed', type=int, default=3407, help='Random seed.')

    parser.add_argument(
        '--adj_renorm',
        action='store_true',
        help='Whether needs re-normalize input adjacency.',
    )
    parser.add_argument(
        '--num_structure_supernodes',
        type=int,
        default=30,
        help='number of supernodes going to be added to the input graph',
    )

    # model parameters
    parser.add_argument(
        '--hops', type=int, default=8, help='Hop of neighbors to be calculated'
    )
    parser.add_argument(
        '--num_structure_tokens',
        type=int,
        default=8,
        help='number of structure-aware virtually coonected neighbors',
    )
    parser.add_argument(
        '--num_content_tokens',
        type=int,
        default=8,
        help='number of content-aware virtually coonected neighbors',
    )

    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden layer size')
    parser.add_argument('--ffn_dim', type=int, default=64, help='FFN layer size')
    parser.add_argument(
        '--n_layers', type=int, default=1, help='Number of Transformer layers'
    )
    parser.add_argument(
        '--n_heads', type=int, default=8, help='Number of Transformer heads'
    )
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout')
    parser.add_argument(
        '--attention_dropout',
        type=float,
        default=0.1,
        help='Dropout in the attention layer',
    )
    parser.add_argument('--split_seed', type=int, default=42, help='split seed')

    # training parameters
    parser.add_argument('--batch_size', type=int, default=2000, help='Batch size')
    parser.add_argument(
        '--epochs', type=int, default=2000, help='Number of epochs to train.'
    )
    parser.add_argument(
        '--tot_updates',
        type=int,
        default=1000,
        help='used for optimizer learning rate scheduling',
    )
    parser.add_argument('--warmup_updates', type=int, default=400, help='warmup steps')
    parser.add_argument('--peak_lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--end_lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument(
        '--weight_decay', type=float, default=0.00001, help='weight decay'
    )
    parser.add_argument(
        '--patience', type=int, default=50, help='Patience for early stopping'
    )

    parser.add_argument(
        '--contrast_weight', type=float, default=0.1, help='Weight for contrastive loss'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.5,
        help='Temperature for contrastive loss',
    )
    parser.add_argument(
        '--number_nerb', type=int, default=20, help='The numbers of neighbor'
    )

    return parser.parse_args()


def graph_contrastive_loss(representations, label, temperature=0.5):

    batch_size, _, dim = representations.shape
    num_label = representations.shape[1] - 1
    representations = F.normalize(representations, p=2, dim=-1)
    node_repr = representations[:, 0, :]
    hyper_repr = representations[:, 1:, :]
    labels = label
    positive_hyper = hyper_repr[torch.arange(batch_size), labels]
    pos_sim = torch.sum(node_repr * positive_hyper, dim=-1)
    node_expanded = node_repr.unsqueeze(1).expand(-1, num_label, -1)
    all_sim = torch.sum(node_expanded * hyper_repr, dim=-1)
    mask = torch.ones(
        (batch_size, num_label), dtype=torch.bool, device=representations.device
    )
    mask[torch.arange(batch_size), labels] = False
    neg_sim = all_sim[mask].view(batch_size, num_label - 1)
    numerator = torch.exp(pos_sim / temperature)
    denominator = numerator + torch.sum(torch.exp(neg_sim / temperature), dim=-1)
    loss = -torch.log(numerator / denominator)
    return loss.mean()


args = parse_args()
print(args)

all_time = time.time()

device = args.device

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
seed = args.seed
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ['PYTHONHASHSEED'] = str(seed)

time1 = time.time()

if args.dataset in ['pubmed', 'photo', 'cs', 'corafull', 'physics']:

    (
        raw_adj_sp,
        original_adj,
        features,
        labels,
        idx_train,
        idx_val,
        idx_test,
        cluster_dict,
    ) = get_dataset(args.dataset, args.num_structure_supernodes, args.split_seed)
    num_labels = len(set(labels.tolist()))
    labelcluster_to_nodes = {
        value: np.array(
            [
                index
                for index, element in enumerate(labels.tolist())
                if element == value and index not in idx_test
            ]
        )
        for value in set(labels.tolist())
    }
    labels = labels.to(device)
elif args.dataset in ['squirrel', 'actor', 'texas']:
    (
        raw_adj_sp,
        original_adj,
        features,
        labels,
        idx_train,
        idx_val,
        idx_test,
        cluster_dict,
    ) = get_hetero_dataset(args.dataset, args.num_structure_supernodes, args.split_seed)
    num_labels = len(set(labels.tolist()))
    labelcluster_to_nodes = {
        value: np.array(
            [
                index
                for index, element in enumerate(labels.tolist())
                if element == value and index not in idx_test
            ]
        )
        for value in set(labels.tolist())
    }
    labels = labels.to(device)
else:

    (
        raw_adj_sp,
        original_adj,
        features,
        labels,
        idx_train,
        idx_val,
        idx_test,
        _,
        cluster_dict,
    ) = get_large_dataset(
        dataset_str=args.dataset,
        split_seed=args.split_seed,
        renormalize=args.adj_renorm,
        num_supernodes=args.num_structure_supernodes,
    )
    num_labels, labelcluster_to_nodes = label_cluster(
        labels, idx_test
    )  # labels is a ndarray matrix, n by c
    labels = np.argmax(labels, axis=1)  # labels is a list, n by 1
    labels = torch.from_numpy(labels).to(device)


time2 = time.time()
get_dataset_time = time2 - time1
print("get_dataset_time cost {}s".format(get_dataset_time))

adj, features_struct, supernode_features_tensor, degrees = (
    utils.add_multiple_supernodes_weight(
        original_adj, features, cluster_dict, args.num_structure_supernodes
    )
)
content_features = utils.re_features_push_content_weight(
    original_adj,
    features,
    args.num_content_tokens,
    num_labels,
    labelcluster_to_nodes,
    degrees,
)

time3 = time.time()
supernodes_time = time3 - time2
supernode_features_tensor = supernode_features_tensor.to(device, dtype=torch.float32)
content_features = content_features.to(device, dtype=torch.float32)

# adj = adj.to(device)
features = features.float()
# features = features.to(device=device)
time4 = time.time()
device_time = time4 - time3

primary_partition_map = {}
for part_id, subgraph in cluster_dict.items():
    node_ids = subgraph.ndata['_ID'].numpy()
    for node_id in node_ids:
        if node_id not in primary_partition_map:
            primary_partition_map[node_id] = part_id

# 全图不使用重叠划分
processed_features = utils.re_features_bfs_sampling_fullgraph(
    raw_adj_sp, adj, features, args.hops, args.number_nerb, device
)  # return (N, k + 1, d)

time5 = time.time()
struct_time = time5 - time4

time6 = time.time()
content_time = time6 - time5
print("supernodes_time cost {}s".format(supernodes_time))
print("device_time cost {}s".format(device_time))
print("struct_time cost {}s".format(struct_time))
print("content_time cost {}s".format(content_time))
sample_time = struct_time + content_time
print("sample_time cost {}s".format(sample_time))

batch_data_train = Data.TensorDataset(processed_features[idx_train], labels[idx_train])
batch_data_val = Data.TensorDataset(processed_features[idx_val], labels[idx_val])
batch_data_test = Data.TensorDataset(processed_features[idx_test], labels[idx_test])

train_data_loader = Data.DataLoader(
    batch_data_train, batch_size=args.batch_size, shuffle=True
)
val_data_loader = Data.DataLoader(
    batch_data_val, batch_size=args.batch_size, shuffle=True
)
test_data_loader = Data.DataLoader(
    batch_data_test, batch_size=int(args.batch_size / 20), shuffle=True
)

token_length = (
    args.hops + min(30, args.num_structure_supernodes) + num_labels + args.number_nerb
)
model = super_TransformerModel_cross(
    token_length=token_length,
    number_nerb=args.number_nerb,
    K_hop=args.hops,
    n_class=labels.max().item() + 1,
    input_dim=features.shape[1] + 1,
    n_layers=args.n_layers,
    num_heads=args.n_heads,
    hidden_dim=args.hidden_dim,
    ffn_dim=args.ffn_dim,
    dropout_rate=args.dropout,
    attention_dropout_rate=args.attention_dropout,
).to(device)

print('model struct:', model)
print('total params:', sum(p.numel() for p in model.parameters()))

optimizer = torch.optim.AdamW(
    model.parameters(), lr=args.peak_lr, weight_decay=args.weight_decay
)
lr_scheduler = PolynomialDecayLR(
    optimizer,
    warmup_updates=args.warmup_updates,
    tot_updates=args.tot_updates,
    lr=args.peak_lr,
    end_lr=args.end_lr,
    power=1.0,
)


def train_valid_epoch(epoch):

    model.train()
    max_mem = 0
    loss_train_b = 0
    acc_train_b = 0
    contrast_loss_b = 0

    if torch.cuda.is_available():
        start_mem = cuda.memory_allocated(device)

    start_time = time.time()
    excucte_time = 0
    load_time = 0
    to_device_time = 0
    n = 0
    for _, item in enumerate(train_data_loader):
        n = n + 1

        time1 = time.time()
        load_time = time1 - start_time + load_time

        nodes_features = item[0].to(device)
        labels = item[1].to(device)
        batch_size = nodes_features.size(0)
        time2 = time.time()
        to_device_time = time2 - time1 + to_device_time
        with torch.no_grad():
            node_embeddings = nodes_features[:, 0, :]

            similarity = torch.matmul(
                F.normalize(node_embeddings, p=2, dim=1),
                F.normalize(supernode_features_tensor, p=2, dim=1).t(),
            )

            k = min(30, supernode_features_tensor.size(0))

            gumbel_noise = -torch.log(
                -torch.log(torch.rand_like(similarity) + 1e-10) + 1e-10
            )
            noisy_similarity = similarity + gumbel_noise

            temperature = 1
            gumbel_softmax_weights = F.softmax(noisy_similarity / temperature, dim=1)

            topk_similarity, topk_indices = torch.topk(
                gumbel_softmax_weights, k=k, dim=1
            )

            expanded_supernode_features = (
                supernode_features_tensor[:, :-1]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

            selected_supernode_features = torch.gather(
                expanded_supernode_features,
                1,
                topk_indices.unsqueeze(-1).expand(
                    -1, -1, expanded_supernode_features.size(2)
                ),
            )

            selected_supernode_features = torch.cat(
                [selected_supernode_features, topk_similarity.unsqueeze(-1)], dim=-1
            )

        expanded_new_features = selected_supernode_features

        expanded_new_features2 = content_features.unsqueeze(0)
        expanded_new_features2 = expanded_new_features2.expand(
            nodes_features.size(0), -1, -1
        )
        nodes_features = torch.cat(
            (nodes_features, expanded_new_features, expanded_new_features2), dim=1
        )

        optimizer.zero_grad()
        output, representations = model(nodes_features, num_labels, epoch)

        loss_classification = F.nll_loss(output, labels)

        loss_contrast = graph_contrastive_loss(representations, labels)
        loss_train = loss_classification + args.contrast_weight * loss_contrast

        loss_train.backward()

        if torch.cuda.is_available():
            batch_max = cuda.memory_allocated(device)
            current_mem = batch_max - start_mem
            max_mem = max(max_mem, current_mem)

        optimizer.step()
        lr_scheduler.step()

        loss_train_b += loss_train.item()
        acc_train = utils.accuracy_batch(output, labels)
        acc_train_b += acc_train.item()

        start_time = time.time()
        excucte_time = start_time - time2 + excucte_time
    print("excucte_time cost {}s".format(excucte_time))
    print("to_device_time cost {}s".format(to_device_time))
    print("load_time cost {}s".format(load_time))

    model.eval()
    loss_val = 0
    acc_val = 0
    for _, item in enumerate(val_data_loader):
        nodes_features = item[0].to(device)
        batch_size = nodes_features.size(0)
        with torch.no_grad():
            node_embeddings = nodes_features[:, 0, :]

            similarity = torch.matmul(
                F.normalize(node_embeddings, p=2, dim=1),
                F.normalize(supernode_features_tensor, p=2, dim=1).t(),
            )

            k = min(30, supernode_features_tensor.size(0))
            # topk_similarity, topk_indices = torch.topk(similarity, k=k, dim=1)
            gumbel_noise = -torch.log(
                -torch.log(torch.rand_like(similarity) + 1e-10) + 1e-10
            )
            noisy_similarity = similarity + gumbel_noise

            temperature = 1
            gumbel_softmax_weights = F.softmax(noisy_similarity / temperature, dim=1)

            topk_similarity, topk_indices = torch.topk(
                gumbel_softmax_weights, k=k, dim=1
            )

            expanded_supernode_features = (
                supernode_features_tensor[:, :-1]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

            selected_supernode_features = torch.gather(
                expanded_supernode_features,
                1,
                topk_indices.unsqueeze(-1).expand(
                    -1, -1, expanded_supernode_features.size(2)
                ),
            )

            selected_supernode_features = torch.cat(
                [selected_supernode_features, topk_similarity.unsqueeze(-1)], dim=-1
            )

        expanded_new_features = selected_supernode_features
        expanded_new_features2 = content_features.unsqueeze(0)
        expanded_new_features2 = expanded_new_features2.expand(
            nodes_features.size(0), -1, -1
        )
        nodes_features = torch.cat(
            (nodes_features, expanded_new_features, expanded_new_features2), dim=1
        )
        labels = item[1].to(device)

        # output, _ = model(nodes_features, num_labels,n,epoch)
        output, _ = model(nodes_features, num_labels, epoch)
        loss_val += F.nll_loss(output, labels).item()
        acc_val += utils.accuracy_batch(output, labels).item()
        val_mem = cuda.max_memory_allocated(device)

    print(
        'Epoch: {:04d}'.format(epoch + 1),
        'loss_train: {:.4f}'.format(loss_train_b),
        'acc_train: {:.4f}'.format(acc_train_b / len(idx_train)),
        'loss_val: {:.4f}'.format(loss_val),
        'acc_val: {:.4f}'.format(acc_val / len(idx_val)),
        'max_mem: {:.2f} MB'.format(max_mem / (1024**2)),
        'start_mem: {:.2f} MB'.format(start_mem / (1024**2)),
        'batch_max: {:.2f} MB'.format(batch_max / (1024**2)),
        'val_mem: {:.2f} MB'.format(val_mem / (1024**2)),
    )

    return loss_val, acc_val, max_mem


def train_valid_epoch_dynamic(epoch):
    model.train()
    max_mem = 0
    loss_train_b = 0
    acc_train_b = 0
    if torch.cuda.is_available():
        start_mem = cuda.memory_allocated(device)

    start_time = time.time()
    excucte_time = 0
    load_time = 0
    to_device_time = 0
    for _, item in enumerate(train_data_loader):
        time1 = time.time()
        load_time = time1 - start_time + load_time

        nodes_features = item[0].to(device)
        labels = item[1].to(device)
        batch_size = nodes_features.size(0)
        time2 = time.time()
        to_device_time = time2 - time1 + to_device_time

        with torch.no_grad():
            node_embeddings = nodes_features[:, 0, :]

            similarity = torch.matmul(
                F.normalize(node_embeddings, p=2, dim=1),
                F.normalize(supernode_features_tensor, p=2, dim=1).t(),
            )

            k = min(30, supernode_features_tensor.size(0))
            gumbel_noise = -torch.log(
                -torch.log(torch.rand_like(similarity) + 1e-10) + 1e-10
            )
            noisy_similarity = similarity + gumbel_noise

            temperature = 1
            gumbel_softmax_weights = F.softmax(noisy_similarity / temperature, dim=1)
            topk_similarity, topk_indices = torch.topk(
                gumbel_softmax_weights, k=k, dim=1
            )

            expanded_supernode_features = (
                supernode_features_tensor[:, :-1]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

            selected_supernode_features = torch.gather(
                expanded_supernode_features,
                1,
                topk_indices.unsqueeze(-1).expand(
                    -1, -1, expanded_supernode_features.size(2)
                ),
            )

            selected_supernode_features = torch.cat(
                [selected_supernode_features, topk_similarity.unsqueeze(-1)], dim=-1
            )

        expanded_new_features = selected_supernode_features
        expanded_new_features2 = content_features.unsqueeze(0)
        expanded_new_features2 = expanded_new_features2.expand(
            nodes_features.size(0), -1, -1
        )

        nodes_features = torch.cat(
            (nodes_features, expanded_new_features, expanded_new_features2), dim=1
        )

        optimizer.zero_grad()
        ###
        output, representations = model(nodes_features, num_labels, epoch)

        loss_classification = F.nll_loss(output, labels)

        loss_contrast = graph_contrastive_loss(representations, labels)

        loss_train = loss_classification + args.contrast_weight * loss_contrast

        loss_train.backward()

        if torch.cuda.is_available():
            batch_max = cuda.memory_allocated(device)
            current_mem = batch_max - start_mem
            max_mem = max(max_mem, current_mem)
        optimizer.step()
        lr_scheduler.step()

        loss_train_b += loss_train.item()
        acc_train = utils.accuracy_batch(output, labels)
        acc_train_b += acc_train.item()

        start_time = time.time()
        excucte_time = start_time - time2 + excucte_time
    print("excucte_time cost {}s".format(excucte_time))
    print("to_device_time cost {}s".format(to_device_time))
    print("load_time cost {}s".format(load_time))

    model.eval()
    loss_val = 0
    acc_val = 0
    for _, item in enumerate(val_data_loader):
        nodes_features = item[0].to(device)
        batch_size = nodes_features.size(0)
        with torch.no_grad():

            node_embeddings = nodes_features[:, 0, :]

            similarity = torch.matmul(
                F.normalize(node_embeddings, p=2, dim=1),
                F.normalize(supernode_features_tensor, p=2, dim=1).t(),
            )

            k = min(30, supernode_features_tensor.size(0))
            # topk_similarity, topk_indices = torch.topk(similarity, k=k, dim=1)
            gumbel_noise = -torch.log(
                -torch.log(torch.rand_like(similarity) + 1e-10) + 1e-10
            )
            noisy_similarity = similarity + gumbel_noise

            temperature = 1
            gumbel_softmax_weights = F.softmax(noisy_similarity / temperature, dim=1)

            topk_similarity, topk_indices = torch.topk(
                gumbel_softmax_weights, k=k, dim=1
            )

            expanded_supernode_features = (
                supernode_features_tensor[:, :-1]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

            selected_supernode_features = torch.gather(
                expanded_supernode_features,
                1,
                topk_indices.unsqueeze(-1).expand(
                    -1, -1, expanded_supernode_features.size(2)
                ),
            )

            selected_supernode_features = torch.cat(
                [selected_supernode_features, topk_similarity.unsqueeze(-1)], dim=-1
            )
        expanded_new_features = selected_supernode_features
        expanded_new_features2 = content_features.unsqueeze(0)
        expanded_new_features2 = expanded_new_features2.expand(
            nodes_features.size(0), -1, -1
        )

        nodes_features = torch.cat(
            (nodes_features, expanded_new_features, expanded_new_features2), dim=1
        )
        labels = item[1].to(device)

        output, _ = model(nodes_features, num_labels, epoch)
        loss_val += F.nll_loss(output, labels).item()
        acc_val += utils.accuracy_batch(output, labels).item()
        val_mem = cuda.max_memory_allocated(device)

    current_val_acc = acc_val / len(idx_val)

    avg_val_acc = acc_val / len(idx_val)
    avg_train_loss = loss_train_b

    convergence_detected = model.update_convergence_status(
        avg_val_acc, epoch, avg_train_loss
    )

    print(
        'Epoch: {:04d}'.format(epoch + 1),
        'loss_train: {:.4f}'.format(loss_train_b),
        'acc_train: {:.4f}'.format(acc_train_b / len(idx_train)),
        'loss_val: {:.4f}'.format(loss_val),
        'acc_val: {:.4f}'.format(acc_val / len(idx_val)),
        'max_mem: {:.2f} MB'.format(max_mem / (1024**2)),
        'start_mem: {:.2f} MB'.format(start_mem / (1024**2)),
        'batch_max: {:.2f} MB'.format(batch_max / (1024**2)),
        'val_mem: {:.2f} MB'.format(val_mem / (1024**2)),
    )

    return loss_val, acc_val, max_mem


def test():
    loss_test = 0
    acc_test = 0
    for _, item in enumerate(test_data_loader):
        nodes_features = item[0].to(device)
        batch_size = nodes_features.size(0)
        with torch.no_grad():

            node_embeddings = nodes_features[:, 0, :]

            similarity = torch.matmul(
                F.normalize(node_embeddings, p=2, dim=1),
                F.normalize(supernode_features_tensor, p=2, dim=1).t(),
            )

            k = min(30, supernode_features_tensor.size(0))

            gumbel_noise = -torch.log(
                -torch.log(torch.rand_like(similarity) + 1e-10) + 1e-10
            )
            noisy_similarity = similarity + gumbel_noise

            temperature = 1
            gumbel_softmax_weights = F.softmax(noisy_similarity / temperature, dim=1)

            topk_similarity, topk_indices = torch.topk(
                gumbel_softmax_weights, k=k, dim=1
            )

            expanded_supernode_features = (
                supernode_features_tensor[:, :-1]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

            selected_supernode_features = torch.gather(
                expanded_supernode_features,
                1,
                topk_indices.unsqueeze(-1).expand(
                    -1, -1, expanded_supernode_features.size(2)
                ),
            )

            selected_supernode_features = torch.cat(
                [selected_supernode_features, topk_similarity.unsqueeze(-1)], dim=-1
            )

        expanded_new_features = selected_supernode_features
        expanded_new_features2 = content_features.unsqueeze(0)
        expanded_new_features2 = expanded_new_features2.expand(
            nodes_features.size(0), -1, -1
        )

        nodes_features = torch.cat(
            (nodes_features, expanded_new_features, expanded_new_features2), dim=1
        )

        labels = item[1].to(device)

        model.eval()
        epoch = 10
        output, _ = model(nodes_features, num_labels, epoch)
        loss_test += F.nll_loss(output, labels).item()
        acc_test += utils.accuracy_batch(output, labels).item()

    print(
        "Test set results:",
        "loss= {:.4f}".format(loss_test),
        "accuracy {}".format(acc_test / len(idx_test)),
    )


train_time = time.time()
stopping_args = Stop_args(patience=args.patience, max_epochs=args.epochs)
early_stopping = EarlyStopping(model, **stopping_args)

peak_memory = 0

for epoch in range(args.epochs):

    loss_val, acc_val, epoch_mem = train_valid_epoch(epoch)

    peak_memory = max(peak_memory, epoch_mem)
    if early_stopping.check([acc_val, loss_val], epoch):
        break

print("Optimization Finished!")
print(f"Peak GPU memory used: {peak_memory / (1024 ** 2):.2f} MB")
print("Train cost {}s".format(time.time() - train_time))
# Restore best model
print('Loading {}th epoch'.format(early_stopping.best_epoch + 1))
model.load_state_dict(early_stopping.best_state)

test()

print("Total time cost {}s".format(time.time() - all_time))
