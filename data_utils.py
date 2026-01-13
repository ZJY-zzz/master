import numpy as np
import pandas as pd 
import scipy.sparse as sp
import torch.utils.data as data

class EarlyStopper:
	def __init__(self, num_trials):
		self.num_trials = num_trials
		self.trial_counter = 0
		self.best_metric = 0

	def is_continuable(self, metric):
		if self.best_metric==0:
			self.best_metric=metric
			return True
		elif metric > self.best_metric:
			self.best_metric = metric
			self.trial_counter = 0
			return True
		elif self.trial_counter + 1 < self.num_trials:
			self.trial_counter += 1
			return True
		else:
			return False

def load_all(dataset, data_path):
	train_rating = data_path + 'trainset_100k.csv'
	test_noisy = data_path + 'testset_100k.csv'

	################# load training data #################	
	train_data = pd.read_csv(
		train_rating, 
		sep=',', header=None, names=['user', 'item', 'noisy'],
		usecols=[0, 1, 2], dtype={0: np.int32, 1: np.int32, 2: np.int32})

	user_num = train_data['user'].max()
	item_num = train_data['item'].max()

	train_data['user']=train_data['user'] - 1
	train_data['item'] = train_data['item'] - 1
	train_data = train_data.values.tolist()

	train_mat = sp.dok_matrix((user_num, item_num), dtype=np.float32)
	train_data_list = []
	train_data_noisy = []
	for x in train_data:
		train_mat[x[0], x[1]] = 1.0
		train_data_list.append([x[0], x[1]])
		train_data_noisy.append(x[2])
	
	user_pos = {}
	for x in train_data_list:
		if x[0] in user_pos:
			user_pos[x[0]].append(x[1])
		else:
			user_pos[x[0]] = [x[1]]

	################# load testing data #################
	noisy_test_mat = sp.dok_matrix((user_num, item_num), dtype=np.float32)

	test_data_noisy = {}
	with open(test_noisy, 'r',encoding='utf-8') as fd:
		line = fd.readline().encode('utf-8').decode('utf-8-sig')
		while line != None and line != '':
			arr = line.split(',')
			u = int(arr[0]) - 1
			i = int(arr[1]) - 1
			if u in test_data_noisy:
				test_data_noisy[u].append(i)
			else:
				test_data_noisy[u] = [i]
			noisy_test_mat[u, i] = 1.0
			line = fd.readline().encode('utf-8').decode('utf-8-sig')

	return train_data_list, test_data_noisy, user_pos, user_num, \
	item_num, train_mat, noisy_test_mat, train_data_noisy


class NCFData(data.Dataset):
	def __init__(self, features,
				num_item, train_mat=None, is_training=0, noisy_or_not=None):
		super(NCFData, self).__init__()
		""" Note that the labels are only useful when training, we thus 
			add them in the ng_sample() function.
		"""
		self.features_ps = features
		self.features_fill = features
		self.noisy_or_not = noisy_or_not
		self.noisy_or_not_fill = noisy_or_not
		self.num_item = num_item
		self.train_mat = train_mat
		self.is_training = is_training
		self.labels = [0 for _ in range(len(features))]
		self.labels_fill = self.labels

	def ng_sample(self):
		assert self.is_training != 2, 'no need to sampling when testing'

		self.features_ng = []
		for x in self.features_ps:
			u = x[0]
			for t in range(1):
				j = np.random.randint(self.num_item)
				while (u, j) in self.train_mat:
					j = np.random.randint(self.num_item)
				self.features_ng.append([u, j])

		labels_ps = [1 for _ in range(len(self.features_ps))]
		labels_ng = [0 for _ in range(len(self.features_ng))]
		self.noisy_or_not_fill = self.noisy_or_not + [1 for _ in range(len(self.features_ng))]
		self.features_fill = self.features_ps + self.features_ng
		assert len(self.noisy_or_not_fill) == len(self.features_fill)
		self.labels_fill = labels_ps + labels_ng

	def __len__(self):
		return len(self.labels)

	def __getitem__(self, idx):
		features = self.features_fill if self.is_training != 2 \
					else self.features_ps
		labels = self.labels_fill if self.is_training != 2 \
					else self.labels
		noisy_or_not = self.noisy_or_not_fill if self.is_training != 2 \
					else self.noisy_or_not

		user = features[idx][0]
		item = features[idx][1]
		label = labels[idx]
		noisy_label = noisy_or_not[idx]

		return user, item, label, noisy_label
