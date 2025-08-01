import numpy as np
from typing import List, Tuple
from time import time

from customTypes.svm import SVMParameters
from customTypes.loggerSettings import LoggerSettings
from components.crossValidation import CrossValidation
from components.logger import Logger

class GridSearch(object):
    def __init__(self, k: int, X: np.ndarray, y: np.ndarray, loggerSettings: LoggerSettings):
        '''
            @param k: The number of folds for the Cross Validation
            @param X: The data with shape (n, m)
            @param y: The targets with shape (n)
        '''
        self.__k: int = k
        self.__X: np.ndarray = X
        self.__y: np.ndarray = y
        self.__logger: Logger = Logger(loggerSettings.folderPath, loggerSettings.fileName, loggerSettings.appendTimestamp)
        

    def run(self, parameterCombinations: List[SVMParameters], title: str = "Grid Search session begins"):
        messages: List[str] = [f"\t\t\t\t\t\t\t\t{title}"]
        for index, combination in enumerate(parameterCombinations):
            messages.append(f"\nModel {index}: {combination}")

        messages.append(f"\n{self.__k} folds")
        messages.append(f"\n{self.__X.shape[0]} data")
        messages.append(f"\n{self.__X.shape[1]} features")

        self.__logger.logData(messages)

        crossValidation: CrossValidation = CrossValidation(self.__k, self.__X, self.__y)

        leaderboard: List[Tuple[int, float]] = []

        for index, combination in enumerate(parameterCombinations):
            start = time()
            accuracy: float = crossValidation.run(combination)
            end = time()
            self.__logger.logData([
                "\n"
                f"\nModel: {index}",
                f"\n{combination}",
                f"\nAccuracy: {round(accuracy * 100, 2)}%"
                f"\nDuration: {round(end - start)} seconds"
            ])
            leaderboard.append((index, accuracy))


        # Sort the accuracies
        leaderboard.sort(key=lambda record: record[1], reverse=True)

        messages: List[str] = []
        for index, record in enumerate(leaderboard):
            messages.append(f"\n#{index + 1} Model {record[0]}: {parameterCombinations[record[0]]}, accuracy = {round(record[1] * 100, 2)}%")
            
        self.__logger.logData(messages)
    
