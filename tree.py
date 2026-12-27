import numpy as np
from dataclasses import dataclass
import base
import clfs
import dataset

@dataclass
class Node:
	id:int
	parent:int
	feature:int
	threshold:float
	dist:np.ndarray
	n_samples:int

class NodeList(list):

	def select(self,fun):
		s_nodes=[node_i for node_i in self
		           if(fun(node_i)) ]
		return NodeList(s_nodes)
    
	def empir_dist(self):
		return self.get_root().dist

	def get_root(self):
		root=self.select(lambda x: x.parent==(-1))
		if(not root):
			raise Exception("No root in node list")
		return root[0]

class Forest(object):
	def __init__( self,
				  trees,
				  n_feats):
		self.trees=trees
		self.n_feats=n_feats
    
	def __getitem__(self,i):
		return self.trees[i]

	@classmethod
	def make(cls,data):
		split=base.Split.random(data,p=1.00)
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
		self._parents= None
	
	def __len__(self):
		return len(self.raw_tree.feature)
	
	@property
	def parents(self):
		if self._parents is None:
			left = self.raw_tree.children_left
			right = self.raw_tree.children_right
			parents = np.full(len(self), -1, dtype=int)  
			inner = np.flatnonzero(left >= 0)             
			parents[left[inner]] = inner
			parents[right[inner]] = inner
			self._parents = parents
		return self.parents
    
	def leafs(self):
		return np.flatnonzero(self.raw_tree.children_left < 0)
	
	def non_leafs(self):
		return np.flatnonzero(self.raw_tree.children_left >= 0)
	
	def nodes(self):
		nodes=NodeList()
		for i in self.non_leafs():
			node_i = Node( id=i,
			               parent=self.parents[i],
			               feature=self.raw_tree.feature[i],
			               threshold=self.raw_tree.threshold[i],
			               dist=self.raw_tree.value[i],
			               n_samples=self.raw_tree.n_node_samples[i])
			nodes.append(node_i)
		return nodes

data=dataset.read_csv("uci/data/lymphography")
print(data.params.sizes_dict)
forest=Forest.make(data)

nodes=forest[0].nodes()
print(nodes.empir_dist())