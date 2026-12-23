import shap
from tabpfn import TabPFNClassifier
import clfs.core,dataset


class TabPFN(clfs.core.Clf):
    NAME="TabPFN"
    def __init__( self):
        self.model=TabPFNClassifier()

    def get_explainer(self,train_x):
        kmeans_summary = shap.kmeans(train_x, 100)
        background_data = kmeans_summary.data        
        return shap.Explainer(self.model.predict_proba, background_data)