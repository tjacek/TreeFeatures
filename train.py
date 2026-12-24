import argparse
import clfs
import dataset
import utils

def make_pred( data_path,
               dir_path,
               clf_types=None):
    if(clf_types is None):
        clf_types=list(clfs.TYPES.keys())
    print(clf_types)
    for id_i,path_i in utils.iter_files(data_path):
        data_i=dataset.read_csv(path_i)
        print(path_i)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="uci/data")
    parser.add_argument("--dir", type=str, default="uci")
    args=parser.parse_args()
    make_pred(args.data,args.dir)
