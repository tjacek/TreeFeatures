import clfs.core,clfs.deep

TYPES={"RF":clfs.core.RF,
       "GRAD":clfs.core.GRAD,
       "LR":clfs.core.LR,
       "SVM":clfs.core.SVM,
       "TabPFN":clfs.deep.TabPFN,
       "TreeTabPFN":clfs.deep.TreeTabPFN,
       "TreeEns":clfs.deep.TreeEnsTabPFN}