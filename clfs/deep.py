import shap
import numpy as np
import json
from tabpfn import TabPFNClassifier
import tree
import base
import clfs.core
import dataset
import utils

class TabPFN(clfs.core.Clf):
    NAME="TabPFN"
    def __init__( self):
        self.model=TabPFNClassifier()

    def get_explainer(self,train_x):
        kmeans_summary = shap.kmeans(train_x, 100)
        background_data = kmeans_summary.data        
        return shap.Explainer(self.model.predict_proba, background_data)

class TreeTabPFN(clfs.core.Clf):
    NAME="TreeTabPFN"
    def __init__( self,
                  model,
                  extractor_factory):
        self.model=model#TabPFNClassifier()
        self.extractor_factory=extractor_factory
        self.extractor=None

    def fit(self,X,y):
        if(self.extractor is None):
            tree_clf=tree.TreeAdapter.make(X,y)
            self.extractor= self.extractor_factory(tree_clf)
        new_X=self.extractor(X)
        self.model.fit(new_X,y)
        return self

    def predict(self,X):
        new_X=self.extractor(X)
        return self.model.predict(new_X)

    def save(self,out_path):
        self.extractor.save(out_path)
    
class TreeTabFactory:
    def __init__( self,
                  feat_type,
                  n_feats=5):
        self.feat_type=feat_type
        self.n_feats=n_feats

    def __call__(self):
        if(self.feat_type=="Basic"):
            extractor_factory=ExctractorFactory(self.n_feats)
        if(self.feat_type=="Product"):
            extractor_factory=ProductFactory(self.n_feats)        
        return TreeTabPFN( model=TabPFNClassifier(),
                           extractor_factory = extractor_factory )
    def __repr__(self):
        return f"TreeTab-{self.feat_type}-{self.n_feats}"

class TreeEnsTabPFN:
    NAME="TreeEns"
    def __init__( self,
                  models,
                  extractor_factory):
        self.models=models
        self.extractor_factory=extractor_factory
        self.extractors=None

    @property
    def n_clfs(self):
        return len(self.models)
    
    def fit(self,X,y):
        if(self.extractors is None):
            rf=clfs.core.RF()
            rf.fit(X,y)
            tree_clfs=[ tree.TreeAdapter(tree_i.tree_)
                    for tree_i in rf.get_trees()] 
            tree_clfs=tree_clfs[:self.n_clfs]
            self.extractors=[self.extractor_factory(tree_i) 
                                 for tree_i in tree_clfs]
        for i,model_i in enumerate(self.models):
            new_X_i=self.extractors[i](X)
            model_i.fit(new_X_i,y)
        return self
    
    def predict(self,X):
        votes=self.raw_votes(X,prob=False)
        pred=[]
        for vote_i in votes.T:
            values, counts = np.unique( vote_i, 
                                        return_counts=True)
            pred.append(values[np.argmax(counts)])
        return pred
    
    def raw_votes(self,X,prob=True):
        votes=[]
        for i,model_i in enumerate(self.models):
            new_X_i=self.extractors[i](X)
            if(prob):
                vote_i=model_i.predict_proba(new_X_i)
            else:
                vote_i=model_i.predict(new_X_i)
#            vote_i=model_i.predict(new_X_i)
            votes.append(vote_i)
        return np.array(votes)

    def save(self,out_path):
        utils.make_dir(out_path)
        for i,extractor_i in enumerate(self.extractors):
            extractor_i.save(f"{out_path}/{i}")
    
    def get_result(self,X,y_true):
        y_pred=self.raw_votes(X,prob=True)
        return base.PartialResults( y_true=y_true,
                                    y_partial=y_pred)

#y_pred,y_true)

class TreeEnsFactory:
    def __init__( self,
                  feat_type,
                  n_feats=5,
                  n_clfs=10):
        self.feat_type=feat_type
        self.n_feats=n_feats
        self.n_clfs=n_clfs

    def __call__(self):
        models=[TabPFNClassifier() 
                for i in range(self.n_clfs)]
        extractor_factory=ExctractorFactory(self.n_feats)
        return TreeEnsTabPFN( models,
                              extractor_factory )

    def __repr__(self):
        return f"TreeEns-{self.feat_type}-{self.n_feats}-{self.n_clfs}"

class Extractor(list):
    def __call__(self,X):
        new_X=[]
        for x_i in X:
            feat_vec=[feat_j(x_i) for feat_j in self]
            new_X.append(np.concatenate([x_i,feat_vec]))
        return np.array(new_X)
    
    def save(self,out_path):
        feat_repr=[ feat_j.to_list() 
                    for feat_j in self ]
        with open(out_path, 'w') as f:
            json.dump(feat_repr, f)

class ExctractorFactory:
    def __init__(self,n_feats=10):
        self.n_feats=n_feats

    def __call__(self,tree_clf):
        nodes=tree_clf.nodes()
        s_nodes=nodes.mutual_info(self.n_feats)
        return Extractor(s_nodes)

class ProductFactory:
    def __init__(self,n_feats=10):
        self.n_feats=n_feats

    def __call__(self,tree_clf):
        nodes=tree_clf.nodes()
        s_nodes=nodes.mutual_info(self.n_feats)
        features=[ nodes.make_product(node_i.id) 
                   for node_i in s_nodes]
        return Extractor(features)
