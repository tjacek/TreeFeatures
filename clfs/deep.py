import shap
import numpy as np
from tabpfn import TabPFNClassifier
import tree
import clfs.core,dataset

class TabPFN(clfs.core.Clf):
    NAME="TabPFN"
    def __init__( self):
        self.model=TabPFNClassifier()

    def get_explainer(self,train_x):
        kmeans_summary = shap.kmeans(train_x, 100)
        background_data = kmeans_summary.data        
        return shap.Explainer(self.model.predict_proba, background_data)

class TreeTabPFN:
    NAME="TreeTabPFN"
    def __init__( self):
        self.model=TabPFNClassifier()
        self.extractor=None

    def fit(self,X,y):
        if(self.extractor is None):
            self.extractor=Extractor.make(X,y)
        new_X=self.extractor(X)
        return self.model.fit(new_X,y)

    def predict(self,X):
        new_X=self.extractor(X)
        return self.model.predict(new_X)

class Extractor(list):

    def __call__(self,X):
        new_X=[]
        for x_i in X:
            node_feat=[node_j.eval(x_i) for node_j in self]
            new_X.append(np.concatenate([x_i,node_feat]))
        return np.array(new_X)

    @classmethod
    def make(cls,X,y):
        clf=tree.TreeAdapter.make(X,y)
        nodes=clf.nodes()
        s_nodes=nodes.mutual_info(10)
        return cls(s_nodes)
