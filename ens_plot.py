import numpy as np
import random
from itertools import combinations
from math import comb
import matplotlib.pyplot as plt
import base
import train
import utils

def ens_acc(in_path):
	paths=get_ens_paths(in_path)
	read=base.PartialResults.read
	for path_i in paths:
		dir_i=train.DataDir(path_i)
		partial=read(f"{dir_i.results}/0.npz")
		mean,std=compute_acc(partial)
		n_clfs=[i+1 for i in range(len(partial))]
		plt.errorbar(n_clfs, mean,
             yerr = std)
		plt.xlabel("n_clfs")
		plt.ylabel("acc")
		plt.title(path_i.split("/")[-1])
		plt.show()

def get_ens_paths(in_path):
	return list(utils.select_dirs(in_path,"Ens"))

def compute_acc(partial,max_iter=100):
	n_clf=len(partial)
	mean,std=[],[]
	for i in range(n_clf):
		subsets_i=make_subsets(n_clf, i+1, max_iter)
		acc=[partial.selected_score(subset_j,"acc")
		        for subset_j in subsets_i]
		mean.append(np.mean(acc))
		std.append(np.std(acc))
	return mean,std

def make_subsets(n, k, max_iter, seed=None):
    if comb(n, k) <= max_iter:
        return list(combinations(range(n), k))
    rng = random.Random(seed)
    random_subsets = set()
    while len(random_subsets) < max_iter:
       	subset = tuple(sorted(rng.sample(range(n), k)))
        random_subsets.add(subset)   
    return list(random_subsets)

ens_acc("uci/outputs")