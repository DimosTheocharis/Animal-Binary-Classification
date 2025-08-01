import numpy as np
from typing import List, Tuple
from sklearn.svm import SVC
from time import time

from customTypes.svm import SVMParameters

class CrossValidation(object):
    '''

    '''
    def __init__(self, k: int, X: np.ndarray, y: np.ndarray):
        '''
            @param k: The number of folds
            @param X: The data with shape (n, m)
            @param y: The targets with shape (n)
        '''
        self.__k: int = k
        self.__X: np.ndarray = X
        self.__y: np.ndarray = y
        self.__multitude: int = self.__X.shape[0]
        self.__dimensionality: int = self.__X.shape[1]


    def run(self, parameters: SVMParameters):
        '''
            Runs k-fold Cross Validation for the given {parameters}. 
            @returns the average accuracy, rounded to 2 decimals
        '''
        chunksX: List[np.ndarray] = np.array_split(self.__X, self.__k)
        chunksY: List[np.ndarray] = np.array_split(self.__y, self.__k)


        totalCorrectPredictions: int = 0

        for i in range(self.__k):
            start = time()
            model: SVC = SVC(kernel=parameters.kernel.value, C=parameters.C, gamma=parameters.gamma, degree=parameters.degree, coef0=parameters.coef0, max_iter=10000)
            xTrain, xValidation = self.__getPartition(chunksX, i)
            yTrain, yValidation = self.__getPartition(chunksY, i)

            model.fit(xTrain, yTrain)
            predictions: np.ndarray = model.predict(xValidation)

            correctPredictions: int = np.sum(predictions == yValidation)
            totalCorrectPredictions += correctPredictions
            end = time()

            print(f"Fold {i+1}: ({correctPredictions}/{xValidation.shape[0]}), {round(end-start)} seconds")

        return totalCorrectPredictions / self.__multitude




    def __getPartition(self, chunks: List[np.ndarray], i: int) -> Tuple[np.ndarray, np.ndarray]:
        '''
            Given the {chunks}, it returns the (trainSet, validationSet) at the given iteration {i} of the
            cross-validation technique as following: \n
            Let's say that, \n
            chunks = [C1, C2, C3, C4, C5, C6, C7, C8, C9, C10] and \n
            i = 7 \n
            Then: \n
            trainSet = the concatenation of C1, C2, C3, C4, C5, C6, C8, C9, C10\n
            validationSet = C7
        '''
        trainSet: np.ndarray = np.empty((0, self.__dimensionality))
        validationSet: np.ndarray = np.empty(0)

        if i == 0:
            # In the first iteration, the first chunk is used as validation set, and the next k-1 as train set
            trainSet = np.concatenate(chunks[1:])
            validationSet = chunks[0]
        elif i == self.__k - 1:
            # In the last iteration, the last chunk is used as validation set, and the previous k-1 as train set
            trainSet = np.concatenate(chunks[0:self.__k-1])
            validationSet = chunks[self.__k-1]
        else:
            # The i-th chunk will be used for validation
            validationSet = chunks[i]

            # Concatenate all chunks leftside the validation chunk
            leftsideChunks: np.ndarray = np.concatenate(chunks[0:i])

            # Concatenate all chunks rightside the validation chunk
            rightsideChunks: np.ndarray = np.concatenate(chunks[i + 1:])

            # Combine leftside and rightside chunks into one tensor that will act as train set
            trainSet = np.concatenate((leftsideChunks, rightsideChunks))

        return trainSet, validationSet