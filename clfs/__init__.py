import clfs.core,clfs.deep

TYPES={"RF":clfs.core.RF,
       "GRAD":clfs.core.GRAD,
       "LR":clfs.core.LR,
       "SVM":clfs.core.SVM,
       "TabPFN":clfs.deep.TabPFN,
       "TreeTabPFN":clfs.deep.TreeTabPFN,
       "TreeEns":clfs.deep.TreeEnsTabPFN}

def clf_factory(clf_type):
    if(clf_type in TYPES):
        return TYPES[clf_type]
    ens,feat_type,n_feats=clf_type
    return clfs.deep.TreeEnsFactory(feat_type,n_feats,n_clfs=10)