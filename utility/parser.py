import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description='AFGCL: Adaptive Fusion Graph Contrastive Learning for Recommendation'
    )
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--dataset', choices=['yelp2018', 'amazon-book'], default='yelp2018')
    parser.add_argument('--log', default='None')
    parser.add_argument('--t', type=float, default=None)
    parser.add_argument('--ssl_lambda', type=float, default=None)
    parser.add_argument('--learn_rate', type=float, default=None)
    return parser.parse_args()
