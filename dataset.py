import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn import preprocessing
import base,utils

class Dataset(object):
    def __init__(self,X,y=None):
        self.X=X
        self.y=y
        self._params=None

    def __len__(self):
        return len(self.y)

    def dim(self):
        return self.X.shape[1]
        
    def n_cats(self):
        return int(max(self.y))+1

    @property
    def params(self):
        if(self._params is None):
            self._params= DatasetParams( self.dim(),
                                         len(self),
                                         self.n_cats(),
                                         self.class_sizes())
        return self._params

    def class_sizes(self):
        cats=  list(set(self.y))
        n_cats= len(cats) 
        params={cat_i:0 for cat_i in cats}
        for y_i in self.y:
            params[y_i]+=1
        return params
    
    def divide(self,split):
        train=self.select(split.train_index)
        test=self.select(split.test_index)
        return train,test
    
    def select(self,index):
        return Dataset(self.X[index],
                       self.y[index])

def read_csv(in_path:str):
    if(type(in_path)!=str):
        return in_path
    df=pd.read_csv(in_path,header=None)
    raw=df.to_numpy()
    X,y=raw[:,:-1],raw[:,-1]
    X= preprocessing.RobustScaler().fit_transform(X)
    return Dataset(X,y)

@dataclass
class DatasetParams:
    feats:int
    samples:int
    cats:int
    sizes_dict:dict
    
    @classmethod
    def from_arr(self,X,y):
        return Dataset(X,y).params()
    
    def __iter__(self):
        return iter(self.to_list())
    
    def to_list(self):
        return [self.feats,self.samples,self.cats]

    def sizes(self):
        return list(self.sizes_dict.values())

    def IR(self):
        sizes=self.sizes()
        return max(sizes)/min(sizes)

def make_df(helper,
            iterable,
            cols,
            multi=False):
    if(helper is None):
        helper=lambda x:x
    lines=[]
    if(multi):
        for arg_i in iterable:
            lines+=helper(arg_i)
    else:
        for arg_i in iterable:
            lines.append(helper(arg_i))
    df=pd.DataFrame.from_records(lines,
                                columns=cols)
    return df 