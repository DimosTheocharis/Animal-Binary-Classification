from enum import Enum

class LayerType(Enum):
    Linear = "Linear"
    Convolutional = "Convolutional"
    MaxPooling = "MaxPooling"
    AveragePooling = "AveragePoooling"
    Flatten = "Flatten"
    Dropout = "Dropout"


class ActivationFunction(Enum):
    ReLU = "ReLU"
    Sigmoid = "Sigmoid"
    Tanh = "Tanh"
    Softplus = "Softplus"
    LeakyReLU = "LeakyReLU"