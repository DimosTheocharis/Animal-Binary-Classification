import numpy as np
from sklearn.metrics import accuracy_score
from time import time
import torch
import random
from typing import List, Tuple, Dict
from PIL import Image

from components.dataLoader import DataLoader, DataClass
from components.crossValidation import CrossValidation
from components.gridSearch import GridSearch
from components.dataHandler import DataHandler
from components.dataSplitter import DataSplitter
from components.dataAugmentation import DataAugmentation
from components.logger import Logger

from utils import displayImage, unflattenRGBImages, fromNdarrayToImage, fromImageToNdarray
from Scenarios import Scenarios

from customTypes.svm import SVMParameters, Kernel
from customTypes.loggerSettings import LoggerSettings
from customTypes.neuralNetworkTypes import LayerType, ActivationFunction

from algorithms.cnn import ConvolutionalNeuralNetwork
from models import Models

random.seed(21)
np.random.seed(21)

Scenarios.trainAndTestModelWithAugmentedData(Models.upDownModel()['model'])

run = False

if run:

    dataHandler: DataHandler = DataHandler()
    dataAugmentation: DataAugmentation = DataAugmentation()

    dogXTrain, dogYTrain, dogXTest, dogYTest = DataLoader("data").readDataForSpecificClass(DataClass.Dog)
    catXTrain, catYTrain, catXTest, catYTest = DataLoader("data").readDataForSpecificClass(DataClass.Cat)

    # Assign 0 to dogs, and 1 to cats
    dogYTrain[:] = torch.tensor([0])
    dogYTest[:] = torch.tensor([0])
    catYTrain[:] = torch.tensor([1])
    catYTest[:] = torch.tensor([1])

    print(catYTest.shape)
    print(type(catYTest[0]))

    xTrain: np.ndarray = np.concatenate((dogXTrain, catXTrain))
    yTrain: np.ndarray = np.concatenate((dogYTrain, catYTrain))
    xTest: np.ndarray = np.concatenate((dogXTest, catXTest))
    yTest: np.ndarray = np.concatenate((dogYTest, catYTest))

    
    



    # ######################################## Data pre-processing ########################################
    # data augment
    xTrain, yTrain = Scenarios.datasetAugmentation(xTrain, yTrain, 6)

    # Normalize data to [0, 1]
    xTrain = dataHandler.minMaxNormalization(xTrain, 0, 1)
    xTest = dataHandler.minMaxNormalization(xTest, 0, 1)

    # Shuffle the data with random arrangement
    xTrain, yTrain = dataHandler.shuffleArrays(xTrain, yTrain)
    xTest, yTest = dataHandler.shuffleArrays(xTest, yTest)

    # Transform the images from 1D to 3D
    xTrain = unflattenRGBImages(xTrain, True)
    xTest = unflattenRGBImages(xTest, True)

    # Transform the images from numpy ndarrays to torch tensors
    xTrain = torch.from_numpy(xTrain).type(torch.float32)
    yTrain = torch.from_numpy(yTrain).type(torch.float32)
    xTest = torch.from_numpy(xTest).type(torch.float32)
    yTest = torch.from_numpy(yTest).type(torch.float32)

    ######################################## Data pre-processing ########################################

    # Define toy datasets, a smaller sub-set of the actual dataset
    trainRate: float = 0.30
    trainSize: int = int(trainRate * xTrain.shape[0])
    validationSize = xTrain.shape[0] - trainSize

    toyXTrain, toyXValidation = DataSplitter.split(xTrain, [trainSize, validationSize])
    toyYTrain, toyYValidation = DataSplitter.split(yTrain, [trainSize, validationSize])


    model = Models.upDownModel()
    print(model["name"])

    logger = Logger("logs", model["name"], appendTimestamp=True)
    printToConsole = False
    logger.logging = False
    logger.logData(model["model"].__str__(), printToConsole=printToConsole)


    print("Shapes: ---")
    print(toyXTrain.shape)
    print(toyYTrain.shape)

    start = time()
    model["model"].fit(toyXTrain, toyYTrain, calculateValidationLoss=True, xValidation=toyXValidation, yValidation=toyYValidation)
    end =  time()

    testAccuracy = model["model"].testAndMeasureAccuracy(xTest, yTest)
    trainAccuracy = model["model"].testAndMeasureAccuracy(xTrain, yTrain)

    logger.logData([f"Accuracy on test set = {round(testAccuracy * 100, 2)}%"], printToConsole=printToConsole)
    logger.logData([f"Accuracy on train set = {round(trainAccuracy * 100, 2)}%"], printToConsole=printToConsole)
    logger.logData([f"Training duration = {round(end - start)}s"], printToConsole=printToConsole)