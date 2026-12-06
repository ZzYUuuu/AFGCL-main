import logging
import os
import random
from datetime import datetime
import numpy as np
import torch
from AFGCL import Trainer
from utility.parser import parse_args
from utility.data_loader import Data


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.cpu else str(args.gpu)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')

    path = f'configure/AFGCL/AFGCL_{args.dataset}.txt'
    with open(path) as stream:
        config = dict(line.strip().split('=', 1) for line in stream if line.strip())
    config = {key.strip(): value.strip() for key, value in config.items()}
    for key in ('t', 'ssl_lambda', 'learn_rate'):
        if getattr(args, key) is not None:
            config[key] = str(getattr(args, key))
    config['dataset'] = args.dataset

    log_dir = os.path.join('log', 'AFGCL', args.dataset)
    os.makedirs(log_dir, exist_ok=True)
    name = datetime.now().strftime('%m%d_%H%M%S') if args.log == 'None' else args.log
    logger = logging.getLogger('train_logger')
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(os.path.join(log_dir, f'{name}.log'))
    handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(handler)
    logger.info(args)
    logger.info('device=%s; candidate layers=[E0,E1,E2,E3]', device)
    print('device:', device)
    for key, value in config.items():
        logger.info('%s : %s', key, value)
        print(f'{key} : {value}')
    dataset = Data(args, config)
    Trainer(config, args, dataset, device, logger).train()


if __name__ == '__main__':
    main()
