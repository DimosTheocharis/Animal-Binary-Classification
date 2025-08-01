from typing import List, Tuple, Dict
import random
from PIL import Image, ImageEnhance

from customTypes.processingType import ProcessingType
from components.dataHandler import DataHandler
from utils import displayImage


class DataAugmentation(object):
    '''
        This class is responsible for providing techniques that make the dataset larger by applying
        image processing techniques 
    '''
    def __init__(self):
        # How much the image is going to be translated at most (at x, y axes independently)
        self.__translationPercentage = 0.1  

        # How many degrees the image is going to be rotated at most (counter-clockwise)
        self.__rotateDegrees = 10

        # How much the image is going to be cropped at most (at x, y axes independently)
        self.__cropPercentage = 0.1

        # How much the image's brightness is going to increase or decrease
        self.__brightnessAdjustment = 2

        # How many more/less images will be generated for each image. Provides randomness
        self.__deviationRate = 0.2

    def augment(self, images: List[Image.Image], labels: List[float], scaleFactor: int = 10) -> Tuple[List[Image.Image], List[float]]:
        '''
            Makes the given {images} set, {scaleFactor} times larger, by applying image modification techniques.

            It also randomly shuffles the images

            @param: scaleFactor: int -> An integer that tells how larger we want the dataset to get
        '''
        augmentedImages: List[Image.Image] = []
        augmentedLabels: List[float] = []
        maxDeviation: int = round(self.__deviationRate * scaleFactor)
        for index, image in enumerate(images):
            # The label of the current {image}
            label = labels[index]

            # How many new images will be generated for the current {image}
            totalAugmentations: int = scaleFactor + random.randint(-maxDeviation, maxDeviation)

            # The generated images, came from augmentation techniques
            newImages: List[Image.Image] = self.imageAugmentation(image, totalAugmentations)

            # Set the labels of the generated images
            newLabels: List[int] = [label for img in newImages]

            augmentedImages.append(image)
            augmentedLabels.append(label)

            augmentedImages.extend(newImages)
            augmentedLabels.extend(newLabels)

        # Shuffle the images and their labels with the same order
        dataHandler: DataHandler = DataHandler()
        # shuffledImages, shuffledLabels = dataHandler.shuffleLists(augmentedImages, augmentedLabels)
        
        return augmentedImages, augmentedLabels



    def imageAugmentation(self, image: Image.Image, totalAugmentations: int) -> List[Image.Image]: 
        '''
            Process the given {image} with the following ways: \n
            * Randomly translates by 10% at most, horizontally and vertically
            * Rotates 10" clockwise or counter-clockwise at most
            * Crops image by 10% at most, at each dimension
            * Increases/decreases the brightness by 20% at most

            @param totalAugmentations: How many images will be generated
            
            @returns: the result images in a list
        '''
        augmentedImages: List[Image.Image] = []

        for i in range(totalAugmentations):
            r = random.randint(0, 3)
            newImage: Image.Image
            if (r == 0):
                newImage = self.__translateImage(image)
            elif (r == 1):
                newImage = self.__rotateImage(image)
            elif (r == 3):
                newImage = self.__cropImage(image)
            else:
                newImage = self.__adjustBrightness(image)
            
            augmentedImages.append(newImage)

        return augmentedImages



    ######################################## PRIVATE METHODS ########################################
    def __translateImage(self, image: Image.Image) -> Image.Image:
        '''
            Moves the given {image} in the x and y direction independently, by some random number. \n

            self.__translationPercentage -> Regulates the translation
        '''
        w: int = round(image.width * self.__translationPercentage)
        h: int = round(image.height * self.__translationPercentage)
        horizontalOffset: int = random.randint(-w, w)
        verticalOffset: int = random.randint(-h, h)

        # Create a new black image of the same size
        resultImage = Image.new("RGB", (image.width, image.height), (0, 0, 0))

        # Paste our image above the black image.
        resultImage.paste(image, (horizontalOffset, verticalOffset))
        resultImage.title = f"Translate (x, y) = ({horizontalOffset}px, {verticalOffset}px)"

        return resultImage


    def __adjustBrightness(self, image: Image.Image) -> Image.Image:
        '''
            Increases or decreases the brightness of the given {image}

            self.__translationPercentage -> Regulates the brightness's adjustment
        '''
        # Create an enhancer for the given {image}
        enhancer: ImageEnhance.Brightness = ImageEnhance.Brightness(image)

        # controls how much color (brightness) will be added or removed.
        brightnessFactor: float = random.randint(10 - self.__brightnessAdjustment, 10 + self.__brightnessAdjustment) / 10 

        # Adjusted image
        resultImage: Image.Image = enhancer.enhance(brightnessFactor)

        resultImage.title = f"Adjust brightness by {brightnessFactor}"

        return resultImage
    
    
    def __rotateImage(self, image: Image.Image) -> Image.Image:    
        '''
            Randomly rotates the given {image} counter-clockwise

            self.__rotateDegrees -> Regulates the rotation
        '''
        angle = random.randint(-self.__rotateDegrees, self.__rotateDegrees)
        resultImage: Image.Image = image.rotate(angle)

        resultImage.title = f"Rotate by {angle} degrees (counter clock-wise)"

        return resultImage
    

    def __cropImage(self, image: Image.Image) -> Image.Image:
        '''
            Crops the given {image} at each dimension (width, height).
            It then resizes the image back to the initial   dimensions

            self.__cropPercentage -> Regulates the cropping
        '''
        width: int = image.width
        height: int = image.height

        # How many pixels will be cropped at each dimension, at most
        maxCropSize: int = round(width * self.__cropPercentage)

        # How many pixels will be cropped at the width
        cropX: int = random.randint(0, maxCropSize)

        # How many pixels will be cropped at the height
        cropY: int = random.randint(0, maxCropSize)

        # The width and the height of the image that will remain after the crop
        cropWindowWidth: int = width - cropX
        cropWindowHeight: int = height - cropY

        left: int = random.randint(0, cropX)
        upper: int = random.randint(0, cropY)
        right: int = left + cropWindowWidth
        lower: int = upper + cropWindowHeight

        resultImage: Image.Image = image.crop([left, upper, right, lower]).resize([width, height])

        resultImage.title = f"Crop at window [left, upper, right, lower] = [{left}, {upper}, {right}, {lower}]"

        return resultImage

        