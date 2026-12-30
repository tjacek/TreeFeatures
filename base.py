import numpy as np
import os.path
from tqdm import tqdm
from sklearn.metrics import accuracy_score,f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
import clfs
import dataset
import utils

class SplitGroup(list):

    def __call__( self,
                  data,
                  clf_type,
                  verbose=True):
#        if(type(clf_type)==str):
        clf_type=clfs.clf_factory(clf_type)
        all_results,all_clfs=[],[]
        if(verbose):
            split_iter=tqdm(self)
        else:
            split_iter=self
        for split_i in split_iter:
            clf_i=clf_type()
            split_i.fit_clf(data,clf_i)
            result_i=split_i.pred(data,clf_i)
            all_results.append(result_i)
            all_clfs.append(clf_i)
        return ResultGroup(all_results),all_clfs

    def lazy_eval( self,
                   data,
                   clf_type,
                   out_path):
        clf_type=clfs.clf_factory(clf_type)
#        raise Exception(type(clf_type))
        out_path=f"{out_path}/{clf_type}"
        utils.make_dir(out_path)
        for i,split_i in enumerate(tqdm(self)):
            out_i=f"{out_path}/{i}.npz"
            if(os.path.exists(out_i)):
                continue
            clf_i=clf_type()
            split_i.fit_clf(data,clf_i)
            result_i=split_i.pred(data,clf_i)
            result_i.save(out_i)

    @classmethod
    def make( cls,
              data,
              n_repeats=1,
              n_splits=10):
        rskf=RepeatedStratifiedKFold(n_repeats=n_repeats, 
                                     n_splits=n_splits, 
                                     random_state=0)
        splits=[]
        for train_index,test_index in rskf.split(data.X,data.y):
            splits.append(Split(train_index,test_index))
        return cls(splits)
    
    def save(self,out_path):
        utils.make_dir(out_path)
        for i,split_i in enumerate(self):
            split_i.save(f"{out_path}/{i}")
    
    @classmethod
    def read(cls,in_path):
        splits=[ Split.read(path_i)
                  for path_i in utils.top_files(in_path)]
        return cls(splits)

class Split(object):
    def __init__(self,train_index,test_index):
        self.train_index=train_index
        self.test_index=test_index
    
    def __call__(self,data):
        train=data.select(self.train_index)
        test=data.select(self.test_index)
        return train,test
        
    def fit_clf(self,data,clf):
        return data.fit_clf(self.train_index,clf)

    def pred(self,data,clf):
        return data.pred(self.test_index,
                         clf=clf)

    def save(self,out_path):
        return np.savez(out_path,self.train_index,self.test_index)

    @classmethod
    def read(cls,in_path):
        raw=list(np.load(in_path).values())
        train_index,test_index=raw[0],raw[1]
        return cls( train_index=train_index,
                    test_index=test_index)

    def __str__(self):
        train_size=self.train_index.shape[0]
        test_size=self.test_index.shape[0]
        return f"train:{train_size},test:{test_size}"     
    
    @classmethod
    def random(cls,n_samples,p=0.9):
        if(type(n_samples)==dataset.Dataset):
            n_samples=len(n_samples)
        train,test=[],[]
        for i in range(n_samples):
            if(np.random.rand()<p):
                train.append(i)
            else:
                test.append(i)
        train,test=np.array(train),np.array(test)
        return cls( train_index=train,
                    test_index=test)

class Result(object):
    def __init__(self,y_pred,y_true):
        self.y_pred=y_pred
        self.y_true=y_true

    @property
    def n_cats(self):
        return max(self.y_true)+1

    def get_score(self,score_type="acc"):
        score= dispatch_score(score_type)
        return score(self.y_pred,self.y_true)#,average='micro')
    
    def save(self,out_path):
        y_pair=np.array([self.y_pred,self.y_true])
        np.savez(out_path,y_pair)
    
    @classmethod
    def read(cls,in_path:str):
        if(type(in_path)==Result):
            return in_path
        raw=list(np.load(in_path).values())[0]
        y_pred,y_true=raw[0],raw[1]
        return cls( y_pred=y_pred,
                    y_true=y_true)

class ResultGroup(list):
    @property
    def n_cats(self):
        return max([result_i.n_cats 
                    for result_i in self]) 

    @classmethod
    def read(cls,in_path:str):
        results=[ Result.read(path_i)
                  for path_i in utils.top_files(in_path)]
        return cls(results)

    def get_score(self,score_type="acc"):
        score=[ result_i.get_score(score_type) 
                for result_i in self]
        return np.mean(score)
    
    def save(self,out_path):
        utils.make_dir(out_path)
        for i,result_i in enumerate(self):
            result_i.save(f"{out_path}/{i}")

def dispatch_score(score_type):
    if(score_type=="acc"):
        return accuracy_score
    if(score_type=="f1"):
        return lambda x,y:f1_score(x,y,average='micro')