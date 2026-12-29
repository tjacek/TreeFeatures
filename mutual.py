import numpy as np
from scipy.stats import entropy 

def compute_mutual_info( node,
                         node_right,
                         node_left):
    h=entropy(node.dist)
    p_right=node_right.n_samples/node.n_samples
    cond_entr= conditional_entropy_term( node_right.dist, 
                                         p_right)
    p_left=node_left.n_samples/node.n_samples
    cond_entr+=conditional_entropy_term( node_left.dist, 
                                         p_left)
    return h - cond_entr

def conditional_entropy_term(p_joint, p_node):
    """Składnik H(T|N) dla jednej wartości n; p_joint[t] = p(t, n)."""
    if p_node == 0:
        return 0.0
    p = np.asarray(p_joint, dtype=float)
    p = p[p > 0]
    return -np.sum(p * np.log(p / p_node))