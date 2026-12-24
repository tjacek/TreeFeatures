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
    def results(self):
        return self["results"]

def make_pred( data_path,
               dir_path,
               clf_types=None):
    if(clf_types is None):
        clf_types=list(clfs.TYPES.keys())
    proxy=ResultDir(dir_path)
    for id_i,path_i in utils.iter_files(data_path):
        data_i=dataset.read_csv(path_i)
        proxy_i=proxy.subproxy(id_i,["splits","results"])
        splits_i=get_splits(proxy_i.splits,data_i)
        utils.make_dir(proxy_i.results)
        for type_j in clf_types:
            print(type_j)
            results,_=splits_i(data_i,type_j)
            results.save(f"{proxy_i.results}/{type_j}")
            print(results.get_score("acc"))

def get_splits(split_path,data):
    split_cls=base.SplitGroup
    if ( not os.path.exists(split_path) or
         len(utils.top_files(split_path))==0):
        splits= split_cls.make( data,
                                n_repeats=1,
                                n_splits=10)
        splits.save(split_path)
    else:
        return split_cls.read(split_path)
    return splits

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="uci/data")
    parser.add_argument("--dir", type=str, default="uci")
    args=parser.parse_args()
    make_pred(args.data,args.dir,["RF","TabPFN"])