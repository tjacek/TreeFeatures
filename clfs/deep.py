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
    def __init__( self,
                  model,
                  extractor_factory):
        self.model=model#TabPFNClassifier()
        self.extractor_factory=extractor_factory
        self.extractor=None

    def fit(self,X,y):
        if(self.extractor is None):
            self.extractor= self.extractor_factory(X,y)
        new_X=self.extractor(X)
        self.model.fit(new_X,y)
        return self

    def predict(self,X):
        new_X=self.extractor(X)
        return self.model.predict(new_X)
    
class TreeTabFactory:
    def __init__( self,
                  feat_type,
                  n_feats=5):
        self.feat_type=feat_type
        self.n_feats=n_feats

    def __call__(self):
        extractor_factory=ExctractorFactory(self.n_feats)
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
            self.extractors=self.extractor_factory(X,y,self.n_clfs)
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
        return pred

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
        extractor_factory=EnsExctractorFactory()
        return TreeEnsTabPFN( models,
                              extractor_factory )

    def __repr__(self):
        n_feats=self.extractor_factory.n_feat
        return f"TreeEns-{self.feat_type}-{n_feats}-{self.n_clfs}"

class Extractor(list):
    def __call__(self,X):
        new_X=[]
        for x_i in X:
            node_feat=[node_j(x_i) for node_j in self]
            new_X.append(np.concatenate([x_i,node_feat]))
        return np.array(new_X)
   
class EnsExctractorFactory:
    def __init__( self,
                  n_feats=5):
        self.n_feats=n_feats

    def __call__(self,X,y,n_clf):
        rf=clfs.core.RF()
        rf.fit(X,y)
        trees=[ tree.TreeAdapter(tree_i.tree_)
                    for tree_i in rf.get_trees()] 
        trees=trees[:n_clf]
        extractors=[]
        for tree_i in trees:
            nodes_i=tree_i.nodes()
            s_nodes=nodes_i.mutual_info(self.n_feats)
            extractor_i=Extractor(s_nodes)
            extractors.append(extractor_i)
        return extractors

class ExctractorFactory:
    def __init__(self,n_feats=10):
        self.n_feats=n_feats

    def __call__(self,X,y):
        clf=tree.TreeAdapter.make(X,y)
        nodes=clf.nodes()
        s_nodes=nodes.mutual_info(self.n_feats)
        return Extractor(s_nodes)

