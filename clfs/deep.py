import shap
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
            self.extractor=make_extractor(X,y)
        new_X=self.extractor(X)
        return self.model.fit(new_X,y)

    def predict(self,X):
        new_X=self.extractor(X)
        return self.model.predict(new_X)

def make_extractor(X,y):
    clf=tree.TreeAdapter.make(X,y)
    raise Exception(clf)