import torch
from torch import nn
import utility.trainer as trainer
import utility.tools as tools
import utility.losses as losses


class AFGCL(nn.Module):
    def __init__(self, config, args, dataset, device):
        super().__init__()
        self.model_name = 'AFGCL'
        self.config, self.dataset, self.device = config, dataset, device
        self.reg_lambda = float(config['reg_lambda'])
        self.ssl_lambda = float(config['ssl_lambda'])
        self.t = float(config['t'])
        self.fusion_tau_g = 0.005
        self.num_gcn_layers = 3
        self.num_candidate_layers = self.num_gcn_layers + 1
        dimension = int(config['embedding_size'])

        self.user_embedding = nn.Embedding(dataset.num_users, dimension)
        self.item_embedding = nn.Embedding(dataset.num_items, dimension)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

        self.layer_logits = nn.Parameter(torch.zeros(self.num_candidate_layers))
        self.W_s = nn.utils.parametrizations.orthogonal(
            nn.Linear(dimension, dimension, bias=False)
        )
        self.W_r = nn.Linear(dimension * 3, dimension, bias=True)
        with torch.no_grad():
            self.W_s.weight = torch.eye(dimension, dtype=torch.float32)
            nn.init.zeros_(self.W_r.weight)
            nn.init.zeros_(self.W_r.bias)

        adjacency = dataset.sparse_adjacency_matrix()
        self.adj_mat = tools.convert_sp_mat_to_sp_tensor(adjacency).to(device)

    def _layer_weights(self):
        return torch.softmax(self.layer_logits, dim=0)

    def _propagate(self):
        embeddings = torch.cat([self.user_embedding.weight, self.item_embedding.weight])
        layers = [embeddings]
        for _ in range(self.num_gcn_layers):
            embeddings = torch.sparse.mm(self.adj_mat, embeddings)
            layers.append(embeddings)
        return layers

    def _fuse_layers(self, layers, weights=None):
        if weights is None:
            weights = self._layer_weights()
        return (torch.stack(layers, dim=1) * weights.view(1, -1, 1)).sum(dim=1)

    def aggregate(self):
        layers = self._propagate()
        users, items = torch.split(
            self._fuse_layers(layers), [self.dataset.num_users, self.dataset.num_items]
        )
        return users, items, layers

    def estimate_layer_scores(self, user, positive, negative, return_loss=False):
        layers = self._propagate()
        norm_layers = [torch.nn.functional.normalize(layer, dim=-1) for layer in layers]
        beta = layers[0].new_full(
            (self.num_candidate_layers,), 1.0 / self.num_candidate_layers, requires_grad=True
        )
        users, items = torch.split(
            self._fuse_layers(norm_layers, beta), [self.dataset.num_users, self.dataset.num_items]
        )
        rec_loss = losses.get_bpr_loss(
            users[user.long()], items[positive.long()], items[negative.long()]
        )
        gradient = torch.autograd.grad(rec_loss, beta, retain_graph=return_loss)[0]
        scores = -gradient.detach()
        return (scores, rec_loss) if return_loss else scores

    @torch.no_grad()
    def initialize_layer_logits(self, gradient_scores):
        if gradient_scores.shape != self.layer_logits.shape or not torch.isfinite(gradient_scores).all():
            raise ValueError('expected finite gradient scores for all candidate layers')
        self.layer_logits.copy_(gradient_scores / self.fusion_tau_g)

    def build_interaction_embedding(self, user, item, users, items, layers):
        weights = self._layer_weights()
        u_idx, i_idx = user.long(), item.long()
        u_norm = users[u_idx].norm(dim=-1, keepdim=True).clamp_min(1e-12)
        i_norm = items[i_idx].norm(dim=-1, keepdim=True).clamp_min(1e-12)
        num_users, num_items = self.dataset.num_users, self.dataset.num_items

        layer_interactions = []
        for layer_emb in layers:
            layer_u, layer_i = torch.split(layer_emb, [num_users, num_items])
            eu_l = layer_u[u_idx] / u_norm
            ei_l = layer_i[i_idx] / i_norm
            eu_unit = torch.nn.functional.normalize(layer_u[u_idx], dim=-1)
            ei_unit = torch.nn.functional.normalize(layer_i[i_idx], dim=-1)
            rel_l = torch.cat([eu_unit, ei_unit, eu_unit * ei_unit], dim=-1)
            r_ui_l = self.W_s(eu_l + ei_l) + self.W_r(rel_l)
            layer_interactions.append(r_ui_l)

        return (torch.stack(layer_interactions, dim=1) * weights.view(1, -1, 1)).sum(dim=1)

    def forward(self, user, positive, negative):
        users, items, layers = self.aggregate()
        user_gcn, pos_gcn, neg_gcn = (
            users[user.long()],
            items[positive.long()],
            items[negative.long()],
        )
        bpr = losses.get_bpr_loss(user_gcn, pos_gcn, neg_gcn)
        regularization = losses.get_reg_loss(
            self.user_embedding(user),
            self.item_embedding(positive),
            self.item_embedding(negative),
        ) * self.reg_lambda
        interaction_embed = self.build_interaction_embedding(user, positive, users, items, layers)
        contrastive = losses.get_fusion_loss(
            user, positive, users, items, interaction_embed, self.t
        ) * self.ssl_lambda
        return [bpr, regularization, contrastive]

    def get_rating_for_test(self, user):
        users, items, _ = self.aggregate()
        return torch.sigmoid(users[user.long()] @ items.t())


class Trainer:
    def __init__(self, config, args, dataset, device, logger):
        self.model = AFGCL(config, args, dataset, device)
        self.config, self.args, self.dataset = config, args, dataset
        self.device, self.logger = device, logger

    def train(self):
        trainer.training(self.model, self.config, self.args, self.dataset, self.device, self.logger)
