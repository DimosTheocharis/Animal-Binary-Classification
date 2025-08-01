from typing import List, Tuple
from PIL import Image
from typing import Dict
import random
import numpy as np
import torch
import os
import json

from components.dataAugmentation import DataAugmentation
from components.dataLoader import DataLoader, DataClass, ReadImagesResponse
from components.dataHandler import DataHandler
from utils import displayImage, fromNdarrayToImage, fromImageToNdarray, channelsLast, unflattenRGBImages
from algorithms.cnn import ConvolutionalNeuralNetwork

class Scenarios:
    @staticmethod
    def imageAugmentation(image: Image.Image) -> None:
        dataAugmentation: DataAugmentation = DataAugmentation()
        augmentedImages: List[Image.Image] = dataAugmentation.imageAugmentation(image, 6)

        for image in augmentedImages:
            displayImage(image)


    @staticmethod
    def datasetAugmentation(X: np.ndarray, y: np.ndarray, scaleFactor: int) -> Tuple[np.ndarray, np.ndarray]:
        '''
            Augments the dataset {X}, together with the labels {y} by {scaleFactor} times. \n

            @input X -> (?, 3072) numpy array for data points of train set \n
            @input y -> (?,) numpy array for the labels of train set \n
            @returns ( (?, 3, 32, 32), (?,) ) numpy arrays for the augmented data points and for the labels as a tuple
        '''
        dataAugmentation: DataAugmentation = DataAugmentation()
        images: List[Image.Image] = [fromNdarrayToImage(sample) for sample in X]
        labels: List[float] = list(y)

        images, labels = dataAugmentation.augment(images, labels, scaleFactor)

        # From lists to numpy arrays
        augmentedX: np.ndarray = np.array([fromImageToNdarray(image) for image in images])
        augmentedY: np.ndarray = np.array(labels)

        return augmentedX, augmentedY
    

    # @staticmethod
    # def augmentDataAndSaveToFolder2():
    #     '''
    #         This function does the following things:
    #         1) Combines dogs and cats into a single numpy array
    #         2) Augments the dataset by creating artificial images for each image, with specific techniques
    #         3) Stores images (initial and augmented) in the folder data/images
    #         4) Stores labels in the folder data/labels as JSON (for example {'image_0.png': 1.0})
    #     '''
    #     random.seed(21)
    #     np.random.seed(21)

    #     imagesDirectory: str = "data/images"
    #     labelsFile: str = "data/labels.json"


    #     dogXTrain, dogYTrain, dogXTest, dogYTest = DataLoader("data").readDataForSpecificClass(DataClass.Dog)
    #     catXTrain, catYTrain, catXTest, catYTest = DataLoader("data").readDataForSpecificClass(DataClass.Cat)

    #     # Assign 0 to dogs, and 1 to cats
    #     dogYTrain[:] = torch.tensor([0])
    #     dogYTest[:] = torch.tensor([0])
    #     catYTrain[:] = torch.tensor([1])
    #     catYTest[:] = torch.tensor([1])

    #     print(1, dogXTrain.shape)

    #     xTrain: np.ndarray = np.concatenate((dogXTrain, catXTrain))
    #     yTrain: np.ndarray = np.concatenate((dogYTrain, catYTrain))

    #     print(2, xTrain.shape)

    #     xTrain, yTrain = Scenarios.datasetAugmentation(xTrain, yTrain, 2)

    #     print(3, xTrain.shape)

    #     # Transform shape (size, channels, width, height) to (size, width, height, channels)
    #     xTrain = channelsLast(xTrain)

    #     print(4, xTrain.shape)
    #     print(5, yTrain.shape)

    #     os.makedirs(imagesDirectory, exist_ok=True)
    #     os.makedirs(os.path.dirname(labelsFile), exist_ok=True)

    #     labels: Dict[str, float] = {}

    #     for i, img_array in enumerate(xTrain):
    #         img: Image.Image = fromNdarrayToImage(img_array)
    #         img.save(os.path.join(imagesDirectory, f'image_{i}.png'))

    #         # Convert labels to float because numpy np.float16 are not JSON serializable
    #         labels[f'image_{i}.png'] = float(yTrain[i])

    #     with open(labelsFile, "w") as f:
    #         json.dump(labels, f)

    
    @staticmethod
    def augmentDataAndSaveToFolder():
        '''
            This function does the following things:
            1) Combines dogs and cats into a single numpy array
            2) Augments the dataset by creating artificial images for each image
            3) Stores the data points in the folder data/augmented/xTrain.npy as a numpy array
            4) Stores the labels in the folder data/augmented/yTrain.npy as a numpy array
        '''
        random.seed(21)
        np.random.seed(21)

        xTrainFile: str = "data/augmented/xTrain.npy"
        yTrainFile: str = "data/augmented/yTrain.npy"


        dogXTrain, dogYTrain, dogXTest, dogYTest = DataLoader("data").readDataForSpecificClass(DataClass.Dog)
        catXTrain, catYTrain, catXTest, catYTest = DataLoader("data").readDataForSpecificClass(DataClass.Cat)

        # Assign 0 to dogs, and 1 to cats
        dogYTrain[:] = torch.tensor([0])
        dogYTest[:] = torch.tensor([0])
        catYTrain[:] = torch.tensor([1])
        catYTest[:] = torch.tensor([1])

        print(1, dogXTrain.shape)

        xTrain: np.ndarray = np.concatenate((dogXTrain, catXTrain))
        yTrain: np.ndarray = np.concatenate((dogYTrain, catYTrain))

        print(2, xTrain.shape)

        # Augmented data
        xTrain, yTrain = Scenarios.datasetAugmentation(xTrain, yTrain, 2)

        print(3, xTrain.shape)

        print(4, xTrain.shape)

        # Make sure files exist
        os.makedirs(os.path.dirname(xTrainFile), exist_ok=True)
        os.makedirs(os.path.dirname(yTrainFile), exist_ok=True)

        # Save data points
        np.save(xTrainFile, xTrain)
        np.save(yTrainFile, yTrain)


    def trainAndTestModelWithAugmentedData(model: ConvolutionalNeuralNetwork):
        '''
            1) Reads augmented data: \n
            \t X from data/augmented/xTrain.npy and \n
            \t y from data/augmented/yTrain.npy \n
            2) Randomly shuffles X,y arrays
            3) Normalizes to [0, 1] 
            4) Transforms to pytorch Tensors
            5) Splits into test set and validation set
        '''
        dataHandler: DataHandler = DataHandler()
        validationRate: float = 0.9

        # Reads data
        xTrain: np.ndarray = DataLoader.readNumpyArray("data/augmented/xTrain.npy")
        yTrain: np.ndarray = DataLoader.readNumpyArray("data/augmented/yTrain.npy")
        
        # Randomly shuffle the arrays
        xTrain, yTrain = dataHandler.shuffleArrays(xTrain, yTrain)

        # Normalizes to [0, 1]
        xTrain = dataHandler.minMaxNormalization(xTrain, 0, 1)

        # Transforms to pytorch Tensor
        xTrain = torch.from_numpy(xTrain).to(torch.float32)
        yTrain = torch.from_numpy(yTrain).to(torch.float32)

        # Split 
        validationSize: int = round(xTrain.shape[0] * validationRate)
        trainSize: int =  xTrain.shape[0] - validationSize
        xTrain, xValidation = torch.split(xTrain, [trainSize, validationSize])
        yTrain, yValidation = torch.split(yTrain, [trainSize, validationSize])

        print(xTrain.shape)
        print(yTrain.shape)
        print(xValidation.shape)
        print(yValidation.shape)

        print(model)

        model.fit(xTrain, yTrain, True, xValidation, yValidation)
        