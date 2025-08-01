import pickle
import numpy as np
import os
import json
import torch
from enum import Enum
from typing import Dict, List, Tuple, TypedDict
from PIL import Image
from utils import unflattenRGBImage, fromImageToNdarray

class DataClass(Enum):
    Airplane=0
    Automobile=1
    Bird=2
    Cat=3
    Deer=4
    Dog=5
    Frog=6
    Horse=7
    Ship=8
    Truck=9


class ReadImagesResponse(TypedDict):
    endOfImages: bool
    data: torch.Tensor
    labels: Dict[str, float]

class DataLoader(object):
    '''
        This class is responsible for reading the data from files inside the folder in the given {folderPath}
    '''
    def __init__(self, folderPath: str, labelsFilePath: str = None):
        self.__folderPath: str = folderPath
        self.__labelsFilePath: str = labelsFilePath


    def readDataForSpecificClass(self, dataClass: DataClass) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        '''
            Returns (xTrain, yTrain, xTest, yTest) np.ndarrays containing data belonging to the given {dataClass} class.
            The data for the train set are taken from the files data_batch_1 to data_batch_5. The test set is contained
            inside test_batch file. \n
            The shape of the returned data is (?, 3072)
        '''
        xTrain: np.ndarray = np.empty((0, 3072))
        yTrain: np.ndarray = np.empty((0))

        for i in range(1, 6):
            newXTrain, newYTrain = self.__readBatchFileForSpecificClass(f"{self.__folderPath}/data_batch_{i}", dataClass)
            xTrain = np.concatenate((xTrain, newXTrain), axis=0)
            yTrain = np.concatenate((yTrain, newYTrain), axis=0)

        xTest, yTest = self.__readBatchFileForSpecificClass(f"{self.__folderPath}/test_batch", dataClass)

        return (xTrain.astype(np.uint8), yTrain.astype(np.float16), xTest.astype(np.uint8), yTest.astype(np.float16))
    
    
    def readTestDataForSpecificClass(self, dataClass: DataClass) -> Tuple[np.ndarray, np.ndarray]:
        '''
            Returns (xTest, yTest) np.ndarrays containing data belonging to the given {dataClass} class.
            The data are contained inside test_batch file. \n
            The shape of the returned data is (1000, 3072) \n

            Types \n
            xTest -> np.uint8 \n
            yTest -> np.float16
        '''
        xTest, yTest = self.__readBatchFileForSpecificClass(f"{self.__folderPath}/test_batch", dataClass)

        return (xTest.astype(np.uint8), yTest.astype(np.float16))

    
    def __readBatchFileForSpecificClass(self, filePath: str, dataClass: DataClass) -> Tuple[np.ndarray, np.ndarray]:
        '''
            Reads the data inside the file in the {filePath}. Then it keeps the data points that belong to the given
            {dataClass}. Lastly it transforms the data from one-row format to image format (width, height, 3)
        '''
        with open(filePath, 'rb') as file:
            dict = pickle.load(file, encoding='bytes')
            dict = {key.decode("utf-8"): dict[key] for key in dict.keys()}

            data: np.ndarray = np.array(dict["data"])
            labels: np.ndarray = np.array(dict["labels"])

            # Find which samples belong to the given {dataClass} class. The array will have boolean values. 
            # True in position j means that j-th sample belongs to the {dataClass} class. 
            mask: np.ndarray = labels == dataClass.value

            X: np.ndarray = np.array(data[mask])
            y: np.ndarray = np.array(labels[mask])

            # Reshape the images to have (32x32x3) shape instead of (3072,0)
            
            #reshapedX: np.ndarray = np.array([unflattenRGBImage(image) for image in X])
        
            return (X, y)
    

    # def readImages(self, start: int, amount: int = None) -> ReadImagesResponse:
    #     '''
    #         Reads as many as {amount} images starting from image_{start}.png and transforms them
    #         into one-dimensional pytorch Tensors 
    #         Also reads the labels of the images
    #         Default value for {amount} = All

    #         @returns {
    #             endOfImages: boolean,
    #             images: torch.Tensor,
    #             labels: Dict[str, float]
    #         }
    #     '''
    #     # The last image that is read
    #     endImage: str

    #     if (not amount):
    #         amount = len(os.listdir(self.__folderPath))

    #     end = start + amount
    #     data: torch.Tensor = []
    #     if (os.path.exists(self.__folderPath)):
    #         print(f"Start image: image_{start}.png")
    #         for i in range(end - 1, start, -1):
    #             if (i % 100 == 0):
    #                 print(i)
    #             imageName: str = f"image_{i}.png"
    #             image: Image.Image = Image.open(os.path.join(self.__folderPath, imageName)).convert("RGB")
    #             if (image):
    #                 # One-dimensional Tensor
    #                 tensor: torch.Tensor =  torch.from_numpy(fromImageToNdarray(image).flatten())
    #                 data.append(tensor)

    #                 # Close image
    #                 image.close()
    #                 endImage = imageName

    #     print(f"End image: {endImage}")
        
    #     endOfImages: bool = False
    #     if (len(data) < amount):
    #         endOfImages = True

    #     # Read labels
    #     labels: Dict[str, float] = []
    #     if (self.__labelsFilePath and os.path.exists(self.__labelsFilePath)):
    #         with open(self.__labelsFilePath, "r") as f:
    #             labels = json.load(f)

    #     res: ReadImagesResponse = {
    #         "endOfImages": endOfImages,
    #         "data": data,
    #         "labels": labels
    #     }

    #     return res

    @staticmethod
    def readNumpyArray(filePath: str) -> np.ndarray:
        if (os.path.exists(filePath)):
            return np.load(filePath)
        else:
            print(f'File in the path {filePath} does not exist!')
