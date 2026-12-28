import numpy as np
import sklearn.tree
from dataclasses import dataclass
import base
import clfs
import dataset
import mutual

@dataclass
class Node:
	id:int
	parent:int
	feature:int
	threshold:float
	dist:np.ndarray
	left_dist:np.ndarray
	right_dist:np.ndarray
	p_left:float
	p_right:float

	def eval(self,x):
		x_f=x[self.feature]
		return int(x_f>self.threshold)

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

	def mutual_info(self,n_feats=10):
		emp_dist=self.empir_dist()
		node_mi=[ - mutual.compute_mutual_info(emp_dist,node_i) 
		           for node_i in self]
		order=np.argsort(node_mi)
		s_nodes=[self[i] for i in order[:n_feats]]
		return NodeList(s_nodes)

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
		return self._parents
    
	def leafs(self):
		return np.flatnonzero(self.raw_tree.children_left < 0)
	
	def non_leafs(self):
		return np.flatnonzero(self.raw_tree.children_left >= 0)
	
	def nodes(self):
		nodes=NodeList()
		for i in self.non_leafs():
			tree=self.raw_tree
			left=tree.children_left[i]
			right=tree.children_right[i]
			n_samples= tree.n_node_samples[i]
			p_left =   tree.n_node_samples[left]/n_samples
			p_right =  tree.n_node_samples[right]/n_samples
			node_i = Node( id=i,
			               parent=self.parents[i],
			               feature=tree.feature[i],
			               threshold=tree.threshold[i],
			               left_dist=tree.value[left][0],
	                       right_dist=tree.value[right][0],
	                       dist=tree.value[i][0],
	                       p_left=p_left,
	                       p_right=p_right
	                     )
			nodes.append(node_i)
		return nodes

	@classmethod
	def make(cls,X,y):
		clf=get_random_tree()
		clf.fit(X,y)
		return cls(clf.tree_)

def get_random_tree():
    return sklearn.tree.DecisionTreeClassifier(max_features='sqrt')

if __name__ == '__main__':
	data=dataset.read_csv("uci/data/lymphography")
	print(data.params.sizes_dict)
	forest=Forest.make(data)
	print(forest[0].nodes().mutual_info())
#nodes=forest[0].nodes()
#print(nodes.empir_dist())