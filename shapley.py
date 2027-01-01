import numpy as np
import shap
from tqdm import tqdm
from dataclasses import dataclass
import train
import utils

@dataclass
class ExpParams:
    data_path:str      
    split_path:str
    out_path:str = None
    clf_type:str = 'RF' 
    k:int = 100 
    
    @property
    def id(self):
        return self.data_path.split("/")[-1]    

    def get_data(self):
        data=dataset.read_csv(self.data_path)
        splits=base.SplitGroup.read(self.split_path)
        return data,splits

    def get_clf(self):
        return clfs.TYPES[self.clf_type]

    def attr_iter(self,attr,values):
        for value_i in values:
            exp_i = ExpParams(**self.__dict__)
            setattr(exp_i, attr, value_i)
            yield exp_i
    
    def data_iter(self):
        if(not os.path.isdir(self.data_path)):
            yield self
            return
        utils.make_dir(self.out_path)
        for id_i,data_i in utils.iter_files(self.data_path):
            split_i=f"{self.split_path}/{id_i}"
            exp_i=ExpParams(**self.__dict__)
            exp_i.data_path=data_i
            exp_i.split_path+=id_i
            exp_i.out_path+=id_i
            yield exp_i

class ShapleyGroup(dict):
    def __iter__(self):
        for value_i in self.values():
            yield value_i
    
    def datasets(self):
        raw=[]
        for shap_i in self.values():
            raw.append(shap_i.data)
        return list(set(raw))
    
    def select(self,text):
        def cond(key):
            data=key.split("_")[0]
            return data==text
        return [value_i
                   for key_i,value_i in self.items()
                       if(cond(key_i))]

    def by_data(self):
        data_dict={}
        for data_i in self.datasets():
            data_dict[data_i]=self.select(data_i)
        return data_dict

    @classmethod 
    def read(cls,in_path):
        paths=utils.bottom_files(in_path)
        shap_matrices={}
        for path_i in paths:
            id_i=path_i.replace(in_path,"")
            data,clf=id_i.split("/")
            shap_i=ShapleyMatrix( data=data,
                                  clf=clf,
                                  matrix=read(path_i))
            shap_matrices[shap_i.id]=shap_i
        return cls(shap_matrices)

def make_shap(shap_exp):
    data,splits=shap_exp.get_data()
    clf_type=shap_exp.get_clf()
    def helper(split_i,clf_i):
        train,test=data.divide(split_i)
        if((shap_exp.k is None) or 
            (shap_exp.k > test.X.shape[0])):
            background_data=train.X
            test_data=test.X
        else:
            background_data = shap.kmeans( train.X, 
                                           shap_exp.k).data
            test_data =shap.kmeans( test.X, 
                                    shap_exp.k).data
        explainer=shap.Explainer( clf_i.model.predict_proba,
                                  background_data)
        shap_values = explainer(test_data)
        return shap_values.values
    print(shap_exp.out_path)
    utils.make_dir(shap_exp.out_path)
    for i,split_i in enumerate(tqdm(splits)):
        out_i=f"{shap_exp.out_path}/{i}"
        clf_i,_=split_i.fit_clf(data,clf_type())
        print(f"Clf trained:{clf_i}")
        values_i=helper(split_i,clf_i)
        np.savez(out_i, values_i)

def compute_shapley( in_path,
                     clf_type="RF",
                     k=None):
    proxy_dir=train.ResultDir(in_path)
    shap_path=proxy_dir["shapley"]
    for id_i,data_i in utils.iter_files(proxy_dir.data):
        split_i=f"{proxy_dir.splits}/{id_i}"
        shap_i=proxy_dir["shapley"] +f"/{id_i}"
        exp_i= ExpParams( data_path=data_i,      
                          split_path=split_i,
                          out_path = shap_i,
                          clf_type= clf_type, 
                          k = 100)
        print(exp_i)
    
#    for exp_i in tqdm(exps):
#        make_shap(exp_i)


if __name__ == '__main__':
    compute_shapley("uci")