import numpy as np
from dataclasses import dataclass
import base
import clfs
import dataset

@dataclass
class NodeDesc:
	id:int
	parent:int
	feature:int
	threshold:float
	dist:np.ndarray
	n_samples:int

class Forest(object):
	def __init__( self,
				  trees,
				  n_feats):
		self.trees=trees
		self.n_feats=n_feats
    
	def __getitem__(self,i):
		return self.trees[i]

	@classmethod
	def make(cls,path):
		data=dataset.read_csv(path)
		split=base.Split.random(data,p=0.9)
		clf_type=clfs.TYPES["RF"]
		clf=clf_type()
		split.fit_clf(data,clf)
		trees=[ TreeAdapter(tree_j.tree_)
		          for tree_j in clf.get_trees()] 
		return cls(trees,data.dim())

class TreeAdapter(object):
	def __init__( self,
		          raw_tree):
		self.raw_tree=raw_tree
		self.parents_= None
	
	def __len__(self):
		return len(self.raw_tree.feature)
	
	@property
	def parents(self):
		if self.parents_ is None:
			left = self.raw_tree.children_left
			right = self.raw_tree.children_right
			parents = np.full(len(self), -1, dtype=int)  
			inner = np.flatnonzero(left >= 0)             
			parents[left[inner]] = inner
			parents[right[inner]] = inner
			self.parents_ = parents
		return self.parents_
    
	def leafs(self):
		return np.flatnonzero(self.raw_tree.children_left < 0)
	
	def non_leafs(self):
		return np.flatnonzero(self.raw_tree.children_left >= 0)
	
	def nodes(self):
		for i in self.non_leafs():
			yield NodeDesc(id=i,
			               parent=self.parents[i],
			               feature=self.raw_tree.feature[i],
			               threshold=self.raw_tree.threshold[i],
			               dist=self.raw_tree.value[i],
			               n_samples=self.raw_tree.n_node_samples[i])

forest=Forest.make("uci/data/lymphography")

forest[0].nodes()