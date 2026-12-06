import torch
from time import time
import utility.tools as tools
import utility.tester as tester
import os
import datetime
import random
import numpy as np


def initialize_adaptive_fusion(model, config, dataset, device, logger):
    warmup_steps = int(config.get('fusion_warmup_steps', 20))

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    initial_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }

    model.train()
    scores = torch.zeros_like(model.layer_logits)
    probe_optimizer = torch.optim.Adam(
        [model.user_embedding.weight, model.item_embedding.weight],
        lr=float(config['learn_rate']),
    )
    try:
        triples = dataset.random_create_user_pos_neg()
        users = torch.as_tensor(triples[:, 0], dtype=torch.long, device=device)
        positives = torch.as_tensor(triples[:, 1], dtype=torch.long, device=device)
        negatives = torch.as_tensor(triples[:, 2], dtype=torch.long, device=device)
        users, positives, negatives = tools.shuffle(users, positives, negatives)
        batches = tools.mini_batch(
            users,
            positives,
            negatives,
            batch_size=int(config['train_batch_size']),
        )
        completed = 0
        for batch_user, batch_pos, batch_neg in batches:
            probe_optimizer.zero_grad()
            batch_scores, rec_loss = model.estimate_layer_scores(
                batch_user, batch_pos, batch_neg, return_loss=True
            )
            scores += batch_scores
            rec_loss.backward()
            probe_optimizer.step()
            completed += 1
            if completed == warmup_steps:
                break
        if completed == 0:
            raise RuntimeError('No mini-batch was available for adaptive fusion warm-up')
        scores /= completed
    finally:
        model.load_state_dict(initial_state)
        model.zero_grad(set_to_none=True)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    model.initialize_layer_logits(scores)
    

def training(model, config, args, dataset, device, logger):
    model.to(device)
    best_recall_epoch, best_recall_1, best_ndcg_1 = 0, 0, 0
    cnt = 0

    initialize_adaptive_fusion(model, config, dataset, device, logger)
    base_lr = float(config['learn_rate'])
    w_s_params = list(model.W_s.parameters())
    w_r_params = list(model.W_r.parameters())
    layer_params = [model.layer_logits]
    special_ids = {id(p) for p in w_s_params + w_r_params + layer_params}
    main_params = [p for p in model.parameters() if id(p) not in special_ids]
    optim = torch.optim.Adam(
        [
            {'params': main_params, 'lr': base_lr},
            {'params': layer_params, 'lr': base_lr * 1e-2},
            {'params': w_s_params, 'lr': base_lr * 1e-3},
            {'params': w_r_params, 'lr': base_lr * 1e-3, 'weight_decay': 1e-2},
        ]
    )
    logger.info(model)
    logger.info(optim)

    for epoch in range(int(config['train_epoch'])):
        start_time = time()

        model.train()

        user_pos_neg_pairs = dataset.random_create_user_pos_neg()
        users = torch.Tensor(user_pos_neg_pairs[:, 0]).long()
        pos_items = torch.Tensor(user_pos_neg_pairs[:, 1]).long()
        neg_items = torch.Tensor(user_pos_neg_pairs[:, 2]).long()

        users = users.to(device)
        pos_items = pos_items.to(device)
        neg_items = neg_items.to(device)

        # shuffle user, pos_items, neg_items
        users, pos_items, neg_items = tools.shuffle(users, pos_items, neg_items)

        num_batch = len(users) // int(config['train_batch_size']) + 1

        for batch_i, (batch_user, batch_pos, batch_neg) in \
                enumerate(tools.mini_batch(users, pos_items, neg_items, batch_size=int(config['train_batch_size']))):

            loss_list = model(batch_user, batch_pos, batch_neg)

            total_loss = 0.

            if batch_i == 0:
                assert len(loss_list) > 1
                total_loss_list = [0.] * len(loss_list)

            for i in range(len(loss_list)):
                loss = loss_list[i]
                total_loss += loss
                total_loss_list[i] += loss.item()

            print('\t Step %d/%d: loss = %.8f' % (batch_i, num_batch, total_loss), end='\r')
            optim.zero_grad()
            total_loss.backward()
            optim.step()
        end_time = time()

        loss = round(sum(total_loss_list) / num_batch, 6)
        loss_strs = str(loss) + "=" + "+".join([str(round(i / num_batch, 6)) for i in total_loss_list])
        print("\t Epoch: %4d| train time %.3f| train loss: %s" % (epoch + 1, end_time - start_time, loss_strs))
        logger.info("\t Epoch: %4d| train time %.3f| train loss: %s" % (epoch + 1, end_time - start_time, loss_strs))

        if epoch % int(config['test_frequency']) == 0:
            if int(config["sparsity_test"]) == 0:
                model_results = tester.testing(model, config, dataset, device)
                cnt += 1
                if model_results['recall'][1] > best_recall_1:
                    cnt = 0
                    best_recall_epoch = epoch + 1
                    best_recall_1 = model_results['recall'][1]
                    best_ndcg_1 = model_results['ndcg'][1]
                print("\t Recall:" + str(model_results['recall']) + "\n\t NDCG:  " + str(model_results['ndcg']))
                logger.info(
                    "\t Recall:" + str(model_results['recall']) + "\n" + "\t" * 7 + " NDCG:  " + str(
                        model_results['ndcg']))

                if cnt > int(config['early_stop']):
                    break
            else:
                result = tester.sparsity_test(dataset, config, model, device)
                if result[0]['ndcg'][1] > best_recall_1:
                    best_report_epoch = epoch + 1
                    best_report_recall = result[0]['ndcg'][1]
                print("\t level_1: recall:", result[0]['recall'], ',ndcg:',
                      result[0]['ndcg'])
                print("\t level_2: recall:", result[1]['recall'], ',ndcg:',
                      result[1]['ndcg'])
                print("\t level_3: recall:", result[2]['recall'], ',ndcg:',
                      result[2]['ndcg'])
                #                 print("\t level_4: recall:", result[3]['recall'],  ',ndcg:',
                #                       result[3]['ndcg'])
                logger.info("\t level_1: recall:" + str(result[0]['recall']) + ',ndcg:' + str(result[0]['ndcg']))
                logger.info("\t level_2: recall:" + str(result[1]['recall']) + ',ndcg:' + str(result[1]['ndcg']))
                logger.info("\t level_3: recall:" + str(result[2]['recall']) + ',ndcg:' + str(result[2]['ndcg']))

    print("\t Model training process completed.")
    print("\t best recall epoch:" + str(best_recall_epoch))
    print("\t best recall:" + str(best_recall_1) + "\t best ndcg:" + str(best_ndcg_1))

    logger.info("\t Model training process completed.")
    logger.info("\t best recall epoch:" + str(best_recall_epoch))
    logger.info("\t best recall:" + str(best_recall_1) + "\t best ndcg:" + str(best_ndcg_1))

    """
    save file to result folder
    """
    current_time = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    result_folder = "results"
    if not os.path.exists(result_folder):
        os.makedirs(result_folder)
    file_path = os.path.join(result_folder, f"{model.model_name}_results_{current_time}.txt")
    with open(file_path, 'w') as file:
        file.write("Model Training Results for {}:\n".format(model.model_name))
        file.write("Best Recall Epoch: " + str(best_recall_epoch) + "\n")
        file.write("Best Recall: " + str(best_recall_1) + "\n")
        file.write("Best NDCG: " + str(best_ndcg_1) + "\n")
        file.write("File created at: " + current_time + "\n")

    handlers = logger.handlers

    for handler in handlers:
        logger.removeHandler(handler)
        handler.close()
