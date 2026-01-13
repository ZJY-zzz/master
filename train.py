import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import evaluate
from model import MF
from data_utils import EarlyStopper
import scipy.stats as stats


def log(x):
    return torch.log(x + 1e-5)


class TrainModel():
    def __init__(self, param, model, user_num, item_num):
        self.param = param
        self.model = model
        self.user_num = user_num
        self.item_num = item_num
        self.seed = param['seed']
        self.top_k = param['top_k']
        self.alpha = self.param.get("alpha", 0.5)
        self.early_stop = param.get("early_stop", False)
        self.early_stop_rounds = param.get("early_stop_rounds", 10)
        self.emb_dim = param.get("emb_dim", 32)
        self.lr = param.get('lr', 0.001)
        self.dropout = self.param.get("dropout", 0.001)
        self.exponent = self.param.get("exponent", 1)
        self.num_gradual = self.param.get("num_gradual", 3000)
        self.drop_rate = self.param.get("drop_rate", 0.2)

        self.aux_model = MF(user_num=user_num, item_num=item_num, K0=self.emb_dim)
        self.aux_model_optim = optim.Adam(self.aux_model.parameters(), lr=self.lr)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        self.print_config()

    def print_config(self):
        print(f"seed: {self.seed}")
        print(f"dataset: {self.param['dataset']}")
        print(
            f"epochs: {self.param['epochs']}, early_stop: {self.early_stop}, early_stop_rounds: {self.early_stop_rounds}")
        print(f"regularization lambda: {self.param['lambda0']}")

    def forward(self, model, user, pos_item):
        neg_item = self.sample_neg_items(user)
        pos_prediction = model(user, pos_item)
        neg_prediction = model(user, neg_item)
        return pos_prediction, neg_prediction, neg_item

    def sample_neg_items(self, user):
        neg_item = []
        for single_user in user:
            j = self.random_choice()
            while (single_user, j) in self.train_mat:
                j = self.random_choice()
            neg_item.append(j)
        neg_item = torch.tensor(neg_item).long().to(self.device)
        return neg_item

    def random_choice(self):
        return np.random.randint(self.item_num)

    def train(self, train_loader,
              test_data_noisy,
              train_mat,
              user_pos,
              ):
        self.train_mat = train_mat
        self.device = self.param.get("device", 'cuda')
        self.aux_model.to(self.device)
        self.model.to(self.device)

        def _on_iteration_start():
            self.optimizer.zero_grad()
            self.aux_model_optim.zero_grad()

        def _on_iteration_end():
            self.aux_model_optim.step()
            self.optimizer.step()

        def RS_train(model):
            count, last_loss = 0, 1e9
            early_stop = EarlyStopper(self.param['early_stop_rounds'])
            for epoch in range(self.param['epochs']):
                model.train()
                for user, item, label, noisy_or_not in train_loader:
                    _on_iteration_start()
                    user = user.to(self.device)
                    item = item.to(self.device)
                    label = label.float().to(self.device)

                    pos_prediction, neg_prediction, neg_item = self.forward(model, user, item)  # ncf  # 2048 160

                    pos_kl_loss, pos_del_kl_loss, pos_keep_index, pos_del_index, aux_pos_prediction = self.KL_loss(
                        user, item, count,
                        pos_prediction)  # 2048 32
                    pos_loss = torch.mean(pos_kl_loss)

                    neg_kl_loss, neg_del_kl_loss, neg_keep_index, neg_del_index, aux_neg_prediction = self.KL_loss(user,
                        neg_item,
                        count,
                        neg_prediction)
                    neg_loss = torch.mean(neg_kl_loss)

                    bce_loss = F.binary_cross_entropy(pos_prediction[pos_keep_index], label[pos_keep_index]) \
                               + F.binary_cross_entropy(neg_prediction[neg_keep_index],
                                                        torch.zeros_like(label)[
                                                            neg_keep_index])
                    loss = pos_loss + neg_loss + bce_loss

                    if len(neg_del_index) > 0:
                        fill_neg_prediction = neg_prediction[neg_del_index]
                        maior_neg_prediction_pruned = neg_prediction[neg_del_index]
                        aux_neg_prediction_pruned = aux_neg_prediction[neg_del_index]

                        spearman_corr, _ = stats.spearmanr(
                            maior_neg_prediction_pruned.detach().cpu().numpy(),
                            aux_neg_prediction_pruned.detach().cpu().numpy())

                        if spearman_corr >= 0.5:
                            kl = self.KL(maior_neg_prediction_pruned,
                                         aux_neg_prediction_pruned) * self.alpha + self.KL(
                                aux_neg_prediction_pruned, maior_neg_prediction_pruned) * (1 - self.alpha)
                            sort_index = torch.argsort(kl, descending=False)
                            index = sort_index[:int(1 * len(sort_index))]
                            if len(index) > 0:
                                filled_label = 0.5*torch.ones_like(index).float().to(self.device)

                                filled_pos_loss = F.binary_cross_entropy(fill_neg_prediction[index], filled_label)
                                filled_kl_loss = torch.mean(neg_del_kl_loss[index])

                                loss = loss + 0.6 * (filled_pos_loss + filled_kl_loss)

                    reg_loss = 0
                    for param in model.parameters():
                        reg_loss += param.norm(2).pow(2)
                    reg_loss = 1 / 2 * reg_loss / float(self.user_num)

                    loss += reg_loss * self.param['lambda0']
                    loss.backward()
                    _on_iteration_end()

                    if count % 200 == 0 and count != 0:
                        print("epoch: {}, iter: {}, loss:{}".format(epoch, count, loss))
                        self.num_pos = self.num_neg = 0

                    count += 1

                noisy_precision, noisy_recall, noisy_NDCG, noisy_MRR \
                    = evaluate.test_all_users(model, 1024, self.item_num, test_data_noisy, user_pos,
                                              self.top_k, device='cuda')

                if early_stop.is_continuable(noisy_recall):
                    continue
                else:
                    print("************** best result *****************")
                    print("Recall {:.4f}-{:.4f}".format(noisy_recall[0], noisy_recall[1]))
                    print("NDCG {:.4f}-{:.4f}".format(noisy_NDCG[0], noisy_NDCG[1]))
                    print("precision {:.4f}-{:.4f}".format(noisy_precision[0], noisy_precision[1]))
                    print("MRR {:.4f}-{:.4f}".format(noisy_MRR[0], noisy_MRR[1]))
                    break

        RS_train(self.model)

        print("############################## Training End. ##############################")
        noisy_precision, noisy_recall, noisy_NDCG, noisy_MRR \
            = evaluate.test_all_users(self.model, 4096, self.item_num, test_data_noisy, user_pos, self.top_k,
                                      device='cuda')

        print("#########################################")
        print("Recall {:.4f}-{:.4f}".format(noisy_recall[0], noisy_recall[1]))
        print("NDCG {:.4f}-{:.4f}".format(noisy_NDCG[0], noisy_NDCG[1]))
        print("precision {:.4f}-{:.4f}".format(noisy_precision[0], noisy_precision[1]))
        print("MRR {:.4f}-{:.4f}".format(noisy_MRR[0], noisy_MRR[1]))

    def KL_loss(self, user, item, count, prediction):
        p = self.aux_model(user, item)
        kl_loss = self.KL(p, prediction) * self.alpha + self.KL(prediction, p) * (1 - self.alpha)
        kl_loss, del_kl_loss, keep_index, del_index = self.prun(user, item, kl_loss, count)

        return kl_loss, del_kl_loss, keep_index, del_index, p


    def drop_rate_schedule(self, iteration):
        drop_rate = np.linspace(0, self.drop_rate ** self.exponent, self.num_gradual)
        if iteration < self.num_gradual:
            return drop_rate[iteration]
        else:
            return self.drop_rate

    def spearman_correlation(self,x, y):
        rank_x = stats.rankdata(x)
        rank_y = stats.rankdata(y)

        d = rank_x - rank_y
        n = len(x)

        corr = 1 - (6 * np.sum(d ** 2)) / (n * (n ** 2 - 1))

        return corr

    def prun(self, user, item, kl_loss, count):
        drop_rate = self.drop_rate_schedule(count)
        drop_rate_N = int(drop_rate * user.shape[0])

        sort_loss_indices = torch.argsort(kl_loss, descending=True)

        keep_index = sort_loss_indices[drop_rate_N:]
        del_index = sort_loss_indices[:drop_rate_N]


        pos_kl_loss = kl_loss[keep_index]
        del_kl_loss = kl_loss[del_index]

        return pos_kl_loss, del_kl_loss, keep_index, del_index


    def KL(self, p1, p2):
        return p1 * log(p1) - p1 * log(p2) + \
               (1 - p1) * log(1 - p1) - (1 - p1) * log(1 - p2)
