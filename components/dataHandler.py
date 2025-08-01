import numpy as np
import random
import torch
from PIL import Image
from typing import Tuple, List
from sklearn.decomposition import PCA
from utils import fromImageToNdarray

class DataHandler(object):
    def __init__(self):
        self.pca: PCA = None


    def shuffleArrays(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        '''
            Randomly shuffles the given dataset {X} and the targets {y} \n
            @returns (newX, newY)
        '''
        # Get an array with indeces from 0 to the multitude of the {X} dataset minus 1
        randomIndices: np.ndarray = np.arange(0, X.shape[0])

        # Shuffle the indices
        np.random.shuffle(randomIndices)

        # Rearrange the {X}, {y} based on the shuffled indices position
        newX = X[randomIndices]
        newY = y[randomIndices]

        return (newX, newY)
    

    def shuffleLists(self, X: List[any], y: List[any]) -> Tuple[List[any], List[any]]:
        '''
            Randomly shuffles the given dataset {X} and the targets {y}
            @returns (newX, newY)
        '''
        combined = list(zip(X, y))
        random.shuffle(combined)
        newX, newY = list(zip(*combined))

        return newX, newY

    def minMaxNormalization(self, X: np.ndarray, min: int, max: int) -> np.ndarray:
        '''
            Normalizes the values of the given dataset {X} to the range [min, max]
        '''
        newX: np.ndarray = self.__normalizeToZeroOne(X)
        newRangeDifference: int = max - min
        newX = newX * newRangeDifference + min

        return newX
    

    def zScoreNormalization(self, X: np.ndarray) -> np.ndarray:
        '''
            Normalizes the values of the given dataset {X} using z-score. That means it applies the formula:
            z = (X - m) / s
            where:
            * m = is the mean of the dataset {X}
            * s = the standard deviation
        '''
        m = X.mean()
        s = X.std()
        newX: np.ndarray = (X - m) / s

        return newX


    def transformLabelsToPositiveNegativeOnes(self, y: np.ndarray) -> np.ndarray:
        '''
            Given the targets {y} of your data, this function transforms the labels from y1, y2 
            to 1, -1. For example in a classification problem where the labels where 2, 3 (class 2 and class 3)
            this function will change them to 1, -1 (positive class and negative class)

            Note: This function assumes that the {y} numpy array will contain only two different labels and 
            not more/less
        '''
        label1: int = y.min()
        label2: int = y.max()

        # Create a list of boolean values with "y == label1". True in position j means that
        # the j-th item is equal to label1. Then access the positions with True value and change 
        # the value to 1 (positive class)
        y[y == label1] = 1

        # Do the same for the other class, but change it to the -1 (negative class)
        y[y == label2] = -1

        return y


    def prepareDataFromImages(self, images: List[Image.Image]) -> torch.Tensor:
        '''
            1) Transforms data from PIL images to numpy arrays
            2) Normalizes to [0, 1]
            3) Flattens the arrays
        '''
        # Transform the first image to numpy array. Make sure that the shape is (1, 3, 32, 32)
        result: np.ndarray = np.expand_dims(fromImageToNdarray(images[0]), axis=0)
        for i in range(1, len(images)):
            sample: np.ndarray = np.expand_dims(fromImageToNdarray(images[i]), axis=0)
            result = np.concatenate((result, sample), axis=0)

        # Normalize to [0, 1]
        result = self.minMaxNormalization(result, 0, 1)

        # Transform it to pytorch tensor
        result = torch.from_numpy(result)

        # Flatten
        result = torch.flatten(result, start_dim=1)

        
        return result


    def __normalizeToZeroOne(self, X: np.ndarray) -> np.ndarray:
        '''
            Normalizes the given data set {X} to the range [0, 1]
        '''
        max: np.uint8 = X.max()
        min: np.uint8 = X.min()

        newX: np.ndarray = (X - min) / (max - min)

        return newX
