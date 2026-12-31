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
	n_samples:int
	dist:np.ndarray
	left:int
	right:int

	def is_root(self):
		return self.id<0
	
	def is_leaf(self):
		return self.left < 0
	
	def __call__(self,x):
		x_f=x[self.feature]
		return int(x_f>self.threshold)

	def get_atomic(self,id):
		return AtomicFeature( feature=self.feature,
							  threshold=self.threshold,
                              positive= (id== self.left))
	def to_list(self):
		return [ int(self.feature),
	             float(self.threshold)]

@dataclass
class AtomicFeature:
	feature:int
	threshold:float
	positive: bool 
	
	def __call__(self,x):
		x_f=x[self.feature]
		return int((x_f>self.threshold) == self.positive) 

	def to_list(self):
		return [ int(self.feature),
	             float(self.threshold),
	             bool(self.positive)]

class ProductFeature(list):
	def __call__(self,x):
		bool_arr=[ feat_i(x) for feat_i in self]
		return np.logical_and.reduce(bool_arr)

	def to_list(self):
		return [ feat_i.to_list() for feat_i in self]

class NodeGroup(dict):
	def select(self,fun):
		s_nodes=[node_i for node_i in self.values()
		           if(fun(node_i)) ]
		return s_nodes

	def get_root(self):
		root=self.select(lambda x: x.parent==(-1))
		if(not root):
			raise Exception("No root in node list")
		return root[0]

	def mutual_info(self,n_feats=10):
		nodes=self.select(lambda node: not node.is_leaf())
		nodes_mi=[]
		for node_i in nodes:
			right_i=self[node_i.right]
			left_i=self[node_i.left]
			info_i= - mutual.compute_mutual_info( node_i,
        		                               right_i,
        		                               left_i)
			nodes_mi.append(info_i)
		order=np.argsort(nodes_mi)
		s_nodes=[nodes[i] for i in order[:n_feats]]
		return s_nodes

	def make_product(self,node_i):
		feats=ProductFeature()
		node_i=self[node_i]
		while(node_i.parent>=0):		
			next_i= self[node_i.parent]
			feat_i= next_i.get_atomic(node_i.id)
			node_i= next_i
			feats.append(feat_i)
		return feats

class TreeAdapter(object):
	def __init__( self,
		          raw_tree):
		self.raw_tree=raw_tree
		self._parents= None
	
	def __len__(self):
		return len(self.raw_tree.feature)
	
	@classmethod
	def make(cls,X,y):
		clf=get_random_tree()
		clf.fit(X,y)
		return cls(clf.tree_)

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
		nodes=NodeGroup()
		for i in range(len(self)):
			tree=self.raw_tree
			node_i = Node( id=i,
			               parent=self.parents[i],
			               feature=tree.feature[i],
			               threshold=tree.threshold[i],
						   n_samples=tree.n_node_samples[i],
						   dist=tree.value[i][0],
						   left=tree.children_left[i],
	                       right=tree.children_right[i]
	                     )
			nodes[node_i.id]=node_i
		return nodes

def get_random_tree():
    return sklearn.tree.DecisionTreeClassifier(max_features='sqrt')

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

if __name__ == '__main__':
	data=dataset.read_csv("uci/data/lymphography")
	print(data.params.sizes_dict)
	forest=Forest.make(data)
	print(forest[0].nodes().mutual_info())
#nodes=forest[0].nodes()
#print(nodes.empir_dist())