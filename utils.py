import os
import re
from collections import namedtuple

def make_dir(path):
    if(not os.path.isdir(path)):
        os.mkdir(path)

def top_files(path):
    if(type(path)==str):
        paths=[ path_i for _,path_i in iter_files(path)]
    else:
        paths=path
    paths=sorted(paths,key=natural_keys)
    return paths

def natural_keys(text):
    return [ atoi(c) for c in re.split('(\\d+)', text) ]

def atoi(text):
    return int(text) if text.isdigit() else text

def iter_files(path):
    if(type(path)==str):
         path=[path]
    for dir_i in path:
        for file_i in os.listdir(dir_i):
            yield  file_i,f'{dir_i}/{file_i}'

class DirProxy(object):
    def __init__(self,dir_path):
        self.path=dir_path
        make_dir(self.path)
        self.files={}
    
    def __iter__(self):
        return iter(self.files.keys())

    def __getitem__(self,key):
        if(not key in self.files):
            path=f"{self.path}/{key}"
            make_dir(path)
            self.files[key]=path
        return self.files[key]

    def subproxy( self,
                  id,
                  keys=None):
        if(keys is None):
            keys=list(self)
        Subproxy = namedtuple("Subproxy",keys)
        values=[f"{self[key_i]}/{id}" 
                    for key_i in keys]
        return Subproxy(*values)

def check_dir(in_path):
    if(not os.path.exists(in_path)):
        return False
    if(len(utils.top_files(split_path))==0):
        return False
    return True

def get_paths(dir_path):
    paths=list(iter_files(dir_path))
    if(not paths):
        raise Exception(f"{dir_path} is empty")
    return paths