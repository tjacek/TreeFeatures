import numpy as np
from scipy.stats import entropy 

def compute_mutual_info(target_dist,node):
    h=entropy(target_dist)
    cond_entr= conditional_entropy_term( node.left_dist, 
                                         node.p_left)
    cond_entr+=conditional_entropy_term( node.right_dist, 
                                         node.p_right)
    return h - cond_entr

def conditional_entropy_term(p_joint, p_node):
    """Składnik H(T|N) dla jednej wartości n; p_joint[t] = p(t, n)."""
    if p_node == 0:
        return 0.0
    p = np.asarray(p_joint, dtype=float)
    p = p[p > 0]
    return -np.sum(p * np.log(p / p_node))