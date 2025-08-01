from enum import Enum

class Kernel(Enum):
    Linear="linear"
    Polynomial="poly"
    RBF="rbf"
    Sigmoid="sigmoid"
    

class SVMParameters(object):
    '''
        Represents a specific combination of values for the hyper-parameters of SVM models.
        
    '''
    def __init__(self, kernel: Kernel, C: float, gamma: float = 0, degree: int = 0, coef0: float = 0):
        self.kernel = kernel
        self.C: float = C
        self.gamma: float = gamma
        self.degree: int = degree
        self.coef0: int = coef0


    def __str__(self):
        return f"SVMParameters(kernel={self.kernel.name}, C={self.C}, gamma={self.gamma}, degree={self.degree}, coef0={self.coef0})"
    
    def __repr__(self):
        return f"SVMParameters(kernel={self.kernel.name}, C={self.C}, gamma={self.gamma}, degree={self.degree}, coef0={self.coef0})"