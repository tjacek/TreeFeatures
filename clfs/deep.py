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
        self.model.fit(new_X,y)
        return self

    def predict(self,X):
        new_X=self.extractor(X)
        return self.model.predict(new_X)

class TreeEnsTabPFN:
    NAME="TreeEns"
    def __init__(self,n_clfs=10):
        self.n_clfs=n_clfs
        self.models=[TabPFNClassifier() 
                        for _ in range(n_clfs)]
        self.extractors=None

    def fit(self,X,y):
        if(self.extractors is None):
            self.extractors=Extractor.make_ensemble(X,y,self.n_clfs)
        for i,model_i in enumerate(self.models):
            new_X_i=self.extractors[i](X)
            model_i.fit(new_X_i,y)
        return self

    def predict(self,X):
        votes=[]
        for i,model_i in enumerate(self.models):
            new_X_i=self.extractors[i](X)
            vote_i=model_i.predict(new_X_i)
            votes.append(vote_i)
        votes=np.array(votes)
        pred=[]
        for vote_i in votes.T:
            values, counts = np.unique( vote_i, 
                                        return_counts=True)
            pred.append(values[np.argmax(counts)])
#        print(pred)
        return pred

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

    @classmethod
    def make_ensemble(cls,X,y,n_clf):
        rf=clfs.core.RF()
        rf.fit(X,y)
        trees=[ tree.TreeAdapter(tree_i.tree_)
                    for tree_i in rf.get_trees()] 
        trees=trees[:n_clf]
        extractors=[]
        for tree_i in trees:
            nodes_i=tree_i.nodes()
            s_nodes=nodes_i.mutual_info(10)
            extractors.append(cls(s_nodes))
        return extractors
