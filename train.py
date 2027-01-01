import os.path
import argparse
import base
import clfs
import dataset
import utils

class ResultDir(utils.DirProxy):
    @property
    def splits(self):
        return self["splits"]
    
    @property
    def outputs(self):
        return self["outputs"]

class DataDir(utils.DirProxy):
    @property
    def results(self):
        return self["results"]
    
    @property
    def model(self):
        return self["model"]

class PredDict(dict):

    def by_clf(self,clf):
        clf_dict={}
        for name_i,df_i in self.items():
            acc = df_i.set_index("clf")["norm_acc"]
            clf_dict[name_i]=acc[clf]
        return clf_dict

    def issubset(self, names):
        return set(names).issubset(self.df_dict.keys())

    def diff(self,clf_x,clf_y):
        x=self.by_clf(clf_x)
        y=self.by_clf(clf_y)
        return { data_i:x[data_i]-y[data_i] for data_i in x}

def make_pred( data_path,
               dir_path,
               clf_types=None):
    if(clf_types is None):
        clf_types=list(clfs.TYPES.keys())
    proxy=ResultDir(dir_path)
    for id_i,path_i in utils.iter_files(data_path):
        print(id_i)
        data_i=dataset.read_csv(path_i)
        proxy_i=proxy.subproxy(id_i,["splits","outputs"])
        splits_i=get_splits(proxy_i.splits,data_i)
        utils.make_dir(proxy_i.outputs)
        for type_j in clf_types:
            factory_j=clfs.clf_factory(type_j)
            factory_name=clfs.get_name(factory_j)
            print(factory_j)
            data_proxy=DataDir(f"{proxy_i.outputs}/{factory_name}") 
            all_clfs=splits_i.lazy_eval( data_i,
                                         factory_j,
                                         data_proxy.results)
            for i,clf_i in enumerate(all_clfs):
                clf_i.save(f"{data_proxy.model}/{i}")

def get_splits( split_path,
                data):
    split_cls=base.SplitGroup
    if ( utils.check_dir(split_path)):
        return split_cls.read(split_path)
    else:
        splits= split_cls.make( data,
                                n_repeats=1,
                                n_splits=10)
        splits.save(split_path)
    return splits

def get_pred(dir_path,verbose=True):
#    reader=base.ResultGroup.read
    paths=utils.get_paths(dir_path)
    df_dict={}
    for id_i,path_i in paths:
        def helper(pair):
            id_j,path_j=pair
            if("Ens" in id_j):
                reader=base.ResultGroup.read_partial
            else:
                reader=base.ResultGroup.read
            result_j=reader(f"{path_j}/results")
            return [id_i,id_j,result_j.get_score("acc")]
        df_i=dataset.make_df( helper=helper,
                              iterable=utils.iter_files(path_i),
                              cols=["data","clf","acc"])
        acc = df_i["acc"]
        df_i["norm_acc"] = (acc - acc.min()) / (acc.max() - acc.min())
        df_i.sort_values(by="norm_acc",inplace=True)        
        if(verbose):
            print(df_i)
        df_dict[id_i]=df_i
    return PredDict(df_dict)    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="uci/data")
    parser.add_argument("--dir", type=str, default="uci")
    parser.add_argument("--cmd", type=str, default="make")
    args=parser.parse_args()
    if(args.cmd=="make"):
        make_pred(args.data,args.dir,[("TreeEns","Product",5)])
    if(args.cmd=="show"):
        get_pred( f"{args.dir}/outputs",
                   verbose=True)