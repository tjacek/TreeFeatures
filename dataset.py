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

    def fit_clf( self,
                 train,clf):
        X_train,y_train=self.X[train],self.y[train]
        history=clf.fit(X_train,y_train)
        return clf,history

    def eval( self,
              train_index,
              test_index,
              clf):
        clf,history=self.fit_clf(train_index,clf)
        result=self.pred(test_index,clf)
        return result,history
    
    def pred(self,test_index,clf):
        if(test_index is None):
            X_test,y_test=self.X,self.y
        else:
            X_test,y_test=self.X[test_index],self.y[test_index]
        y_pred=clf.predict(X_test)
        return base.Result(y_pred,y_test)
    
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