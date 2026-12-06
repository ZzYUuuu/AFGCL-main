import torch


def get_bpr_loss(user_embed, pos_embed, neg_embed):

    pos_scores = torch.sum(torch.mul(user_embed, pos_embed), dim=1)
    neg_scores = torch.sum(torch.mul(user_embed, neg_embed), dim=1)

    loss = -torch.log(torch.sigmoid(pos_scores-neg_scores) + 10e-8)

    return torch.mean(loss)


def get_reg_loss(*embeddings):
    reg_loss = 0
    for embedding in embeddings:
        reg_loss += 1 / 2 * embedding.norm(2).pow(2) / float(embedding.shape[0])
    return reg_loss


def get_fusion_loss(user, item, embedding1, embedding2, interaction_embed, temperature):
    user_embed = torch.nn.functional.normalize(embedding1[user.long()], dim=-1)
    item_embed = torch.nn.functional.normalize(embedding2[item.long()], dim=-1)

    base_norm = (user_embed + item_embed).norm(dim=-1, keepdim=True).clamp_min(1e-12)
    interaction_embed = torch.nn.functional.normalize(interaction_embed, dim=-1) * base_norm

    candidates = torch.cat([user_embed, item_embed], dim=0)
    logits = torch.matmul(interaction_embed, candidates.transpose(0, 1)) / temperature
    log_denom = torch.logsumexp(logits, dim=1)

    pos_u = (interaction_embed * user_embed).sum(dim=-1) / temperature
    pos_i = (interaction_embed * item_embed).sum(dim=-1) / temperature

    loss_u = -(pos_u - log_denom)
    loss_i = -(pos_i - log_denom)
    return 0.5 * (loss_u + loss_i).mean()

