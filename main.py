import argparse
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.utils.data as data

import data_utils
from model import NCF
from train import TrainModel

def main(param):
    cudnn.benchmark = True
    torch.manual_seed(param['seed'])  # cpu
    torch.cuda.manual_seed(param['seed'])  # gpu
    np.random.seed(param['seed'])  # numpy
    random.seed(param['seed'])  # random and transforms
    torch.backends.cudnn.enabled =  True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True  # cudnn

    def worker_init_fn(worker_id):
        np.random.seed(param['seed'] + worker_id)

    data_path = f"{param['datadir']}/{param['dataset']}/"

    ############################## PREPARE DATASET ##########################
    train_data, test_data_noisy, user_pos, user_num, item_num, train_mat, \
    noisy_test_mat, train_data_noisy = data_utils.load_all(param['dataset'], data_path)

    # construct the train and test datasets
    train_dataset = data_utils.NCFData(
        train_data, item_num, train_mat, is_training=0, noisy_or_not=train_data_noisy)

    train_loader = data.DataLoader(train_dataset,
                                   batch_size=param.get('batch_size', 2048), shuffle=True, num_workers=0, pin_memory=True,
                                   worker_init_fn=worker_init_fn)


    print("data loaded! user_num:{}, item_num:{} train_data_len:{} ".format(user_num, item_num,
                                                                                            len(train_data)))

    model = NCF(user_num, item_num, param.get("factor_num", 32), param.get('num_layers', 3),
                dropout=param.get('dropout', 0))

    train_loader.dataset.ng_sample()

    train_model = TrainModel(param, model, user_num, item_num)
    train_model.train(train_loader,test_data_noisy, train_mat, user_pos)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', type=str, default=r'./data')
    parser.add_argument('--dataset', type=str, default='ml-100k',
                        help='dataset used for training')
    parser.add_argument("--epochs", type=int, default=500, help="training epoches")
    parser.add_argument("--top_k", type=list, default=[5, 20], help="compute metrics@top_k")
    parser.add_argument("--alpha", type=int, default=0, help='weight between two KL divergence')
    parser.add_argument("--lambda0", type=float, default=0.00001, help='regularization parameter')
    parser.add_argument("--early_stop", type=int, default=False, help='whether to early stop according the training loss')
    parser.add_argument("--seed", type=int, default=2023)

    parser.add_argument("--dropout", type=float, default=0.0, help="dropout rate")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=2048, help="batch size for training")
    parser.add_argument("--factor_num", type=int, default=32, help="predictive factors numbers in the model")
    parser.add_argument("--num_layers", type=int, default=3, help="number of layers in MLP model")
    parser.add_argument("--device", default='cuda', help='cuda or cpu')
    parser.add_argument("--emb_dim", type=int, default=32, help='embedding dimension of the Gamma model')
    parser.add_argument("--early_stop_rounds", type=int, default=20,
                        help='early stop after how many iteration rounds non decreasing')
    parser.add_argument("--exponent", type=float, default=1, help='store')
    parser.add_argument("--num_gradual", help='store_true', default=3000)
    parser.add_argument("--drop_rate", type=float, default=0.1, help="dropout rate")

    args = parser.parse_args()


    main({
        'datadir': args.datadir,
        'dataset': args.dataset,
        'epochs': args.epochs,
        'top_k': args.top_k,
        'alpha': args.alpha,
        'lambda0': args.lambda0,
        'early_stop': args.early_stop,
        "seed": args.seed,
        'dropout': args.dropout,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'factor_num': args.factor_num,
        'num_layers': args.num_layers,
        'device': args.device,
        'emb_dim': args.emb_dim,
        'early_stop_rounds': args.early_stop_rounds,
        'num_gradual': args.num_gradual,
        'drop_rate': args.drop_rate,
        'exponent': args.exponent,
    })
