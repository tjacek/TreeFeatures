from dataclasses import dataclass

class NodeDesc:
	id:int
	feature:int
	threshold:float
    dist
    n_samples:int

class TreeAdapter(object):
	def __init__( self,
		          raw_tree):
		self.raw_tree=raw_tree