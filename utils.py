import numpy as np
from PIL import Image
from sklearn.svm import SVC
from time import time
import math
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def displayImage(sample: np.ndarray | Image.Image):
    '''
        Creates an image from the given {sample} (1D or 3D) and then
        displays that image.

        Note: If sample is already a Pillow Image, the it just displays it
    '''
    image: Image.Image
    if (isinstance(sample, Image.Image)):
        image = sample
    else:
        image: Image.Image = fromNdarrayToImage(sample)
    
    plt.imshow(image)
    plt.title(getattr(image, "title", "No title"))
    plt.show()


def fromNdarrayToImage(sample: np.ndarray) -> Image.Image:
    '''
        Creates and returns an Image.Image object from the given {sample} ndarray.
        If the given {sample} has 1 dimension, it transforms it to 3 dimensions (width, height, channels)

        Otherwise it keeps it as be.
    '''
    # Get a copy of the given {sample}
    data = sample.copy()

    # Check if {sample} is 1D, and if that's true transform it to 3D (width, height, channels)
    if (sample.ndim == 1):
        data = unflattenRGBImage(data, channelsFirst=False)
    elif (sample.ndim == 3):
        # Make sure that the format is (width, height, channels) and not (channels, width, height)
        if (sample.shape[1] == sample.shape[2]):
            data = data.reshape((sample.shape[1], sample.shape[2], sample.shape[0]))
        
    image: Image.Image = Image.fromarray(data, mode="RGB")
    
    return image

def fromImageToNdarray(image: Image.Image) -> np.ndarray:
    '''
        Transforms the given {image} to (channels, width, height) numpy array
    '''
    width: int = image.width
    height: int = image.height

    sample = np.array(image).reshape((3, width, height))
    
    return sample


# def flattenRGBImages(images: np.ndarray) -> np.ndarray:


def unflattenRGBImages(images: np.ndarray, channelsFirst: bool):
    '''
        Transforms the given set of 1D {images} to 3D (channels, width, height)

        @param channelsFirst: Whether the shape will be (channels, width, height) or (width, height, channels)
    '''
    reshaped: np.ndarray = np.array([unflattenRGBImage(image, channelsFirst) for image in images])
    return reshaped


def unflattenRGBImage(image: np.ndarray, channelsFirst: bool = True) -> np.ndarray:
    '''
        Transforms the given (?,) array to (3,r,r) or (r,r,3) image,
        where r = sqrt(? / 3)

        @param channelsFirst: If true, the shape will be (3,r,r), otherwise it will be (r,r,3)

        for example transforms (3072,) to (3, 32, 32) or (32, 32, 3)
    '''
    if (image.ndim == 3):
        return image
    channelLength = int(image.shape[0] / 3)

    # Get the size of the image (size = width = height)
    r = int(math.sqrt(channelLength))

    red: np.ndarray = image[0 : channelLength * 1].reshape((r, r))
    green: np.ndarray = image[channelLength * 1 : channelLength * 2].reshape((r, r))
    blue: np.ndarray = image[channelLength * 2 : channelLength * 3].reshape((r, r))

    data: np.ndarray 
    if (channelsFirst):
        data = np.stack((red, green, blue), axis=0)
    else:
        data = np.stack((red, green, blue), axis=-1)

    return data



def channelsLast(samples: np.ndarray) -> np.ndarray:
    '''
        Transforms the given {samples} to have shape (size, width, height, channels)
    '''
    if (samples.ndim == 4):
       return samples.reshape((samples.shape[0], samples.shape[2], samples.shape[3], samples.shape[1]))
