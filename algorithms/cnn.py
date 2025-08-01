import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Dict
import matplotlib.pyplot as plt

from customTypes.neuralNetworkTypes import LayerType, ActivationFunction
from algorithms.nn import BaseNeuralNetwork

class ConvolutionalNeuralNetwork(BaseNeuralNetwork):
    '''
        The constructor expect values for the hyper-parameters:
        * epochs, default 100
        * learningRate, default 0.01
        * batchSize: If not specified, then when training will receive the multitude of the train set \n
        and the layers of the network as a list of dictionaries that follow the format: \n
        * Convolutional layers: {"type": LayerType, "inChannels: int, "outChannels": int, "kernelSize": int, "stride": int, "padding": int, "activationFunction": ActivationFunction}
        * Pooling Layers: {"type": LayerType, "kernelSize": int, "stride": int}
        * Linear layers: {"type": LayerType, "inFeatures": int, "outFeatures": int, "activationFunction": ActivationFunction}
        * Dropout layers: {"type" LayerType, "rate": float}
        * Flatten layer: {"type: LayerType}
    '''
    def __init__(self,
            layers: List[Dict] = [],
            epochs: int = 100,
            learningRate: float = 0.01,
            batchSize: int | None = None,
            weightDecay: float = 0
        ):
        
        super().__init__()
        
        self._epochs: int = epochs
        self._learningRate: float = learningRate
        self._batchSize: int | None = batchSize
        self._weightDecay: float = weightDecay
        self._flattenedOut: bool = False

        self._model: nn.Sequential = nn.Sequential()
        for layer in layers:
            if layer["type"] == LayerType.Convolutional:
                self._model.append(nn.Conv2d(layer["inChannels"], layer["outChannels"], layer["kernelSize"], layer["stride"], layer["padding"]))
                
                if "batchNorm" in layer and layer["batchNorm"] == True:
                    self._model.append(nn.BatchNorm2d(layer["outChannels"]))

                if layer["activationFunction"] == ActivationFunction.ReLU:
                    self._model.append(nn.ReLU())
                elif layer["activationFunction"] == ActivationFunction.Sigmoid:
                    self._model.append(nn.Sigmoid())
                elif layer["activationFunction"] == ActivationFunction.Softplus:
                    self._model.append(nn.Softplus())
                elif layer["activationFunction"] == ActivationFunction.LeakyReLU:   
                    self._model.append(nn.LeakyReLU())
                elif layer["activationFunction"] == ActivationFunction.Tanh:
                    self._model.append(nn.Tanh())

            elif layer["type"] == LayerType.MaxPooling:
                self._model.append(nn.MaxPool2d(layer["kernelSize"], stride=layer["stride"]))

            elif layer["type"] == LayerType.AveragePooling:
                self._model.append(nn.AvgPool2d(layer["kernelSize"], stride=layer["stride"]))

            elif layer["type"] == LayerType.Flatten:
                self._model.append(nn.Flatten())
                self._flattenedOut = True

            elif layer["type"] == LayerType.Dropout:
                if (self._flattenedOut):
                    self._model.append(nn.Dropout1d(layer["rate"]))
                else:
                    self._model.append(nn.Dropout2d(layer["rate"]))

            elif layer["type"] == LayerType.Linear:
                self._model.append(nn.Linear(layer["inFeatures"], layer["outFeatures"], bias=True, dtype=torch.float32))
                
                if "batchNorm" in layer and layer["batchNorm"] == True:
                    self._model.append(nn.BatchNorm1d(layer["outFeatures"]))

                if layer["activationFunction"] == ActivationFunction.ReLU:
                    self._model.append(nn.ReLU())
                elif layer["activationFunction"] == ActivationFunction.Sigmoid:
                    self._model.append(nn.Sigmoid())
                elif layer["activationFunction"] == ActivationFunction.Softplus:
                    self._model.append(nn.Softplus())
                elif layer["activationFunction"] == ActivationFunction.LeakyReLU:   
                    self._model.append(nn.LeakyReLU())
                elif layer["activationFunction"] == ActivationFunction.Tanh:
                    self._model.append(nn.Tanh())

    def fit(
            self, 
            xTrain: torch.Tensor, 
            yTrain: torch.Tensor, 
            calculateValidationLoss: bool = False,
            xValidation: torch.Tensor | None = None, 
            yValidation: torch.Tensor | None = None
        ):
        '''
            Feeds {xTrain} data to the model and measures the accuracy comparing the prediction of the model
            with the {yTrain}
        '''
        
        self._batchSize: int = self._batchSize if self._batchSize != None else xTrain.shape[0]
        self.train()

        # I will calculate the loss of my network's prediction with Binary Cross-Entropy Loss
        criterion: torch.nn.BCEWithLogitsLoss = torch.nn.BCEWithLogitsLoss()

        # Set Adam as optimizer
        optimizer = torch.optim.Adam(self.parameters(), lr=self._learningRate, weight_decay=self._weightDecay)
        #optimizer = torch.optim.SGD(self.parameters(), lr=self._learningRate, momentum=0.9)

        # Store the loss of the network running in the train and validation sets, for each epoch 
        trainLosses: List[float] = []
        validationLosses: List[float] = []

        # Create a DataLoader object with a batch size for the train set
        print("give, datasets shapes")
        print(xTrain.shape)
        print(yTrain.shape)
        trainDataset = TensorDataset(xTrain, yTrain)

        trainLoader = DataLoader(trainDataset, self._batchSize, shuffle=True)

        for i in range(self._epochs):
            trainBatchLosses: List[float] = []
            validationBatchLosses: List[float] = []

            for batchID, (xBatch, yBatch) in enumerate(trainLoader):
                # Feed forward the xBatch data to the network. Reshape from (batchSize, 1) to (batchSize)
                yPredictionForTrainSet: torch.Tensor = self(xBatch).squeeze(1)

                # Compute the loss of the network running in the train set
                trainLoss: torch.Tensor = criterion(yPredictionForTrainSet, yBatch)
                trainBatchLosses.append(trainLoss.item())
                
                if (calculateValidationLoss):
                    # Feed forward the xValidation data to the network. Reshape from (batchSize, 1) to (batchSize)
                    yPredictionForValidationSet: torch.Tensor = self(xValidation).squeeze(1)

                    # Compute the loss of the network running in the validation set
                    validationLoss: torch.Tensor = criterion(yPredictionForValidationSet, yValidation)
                    validationBatchLosses.append(validationLoss.item())

                # Set the gradients to zero
                self.zero_grad()
                

                # Back propagation
                trainLoss.backward()
                optimizer.step()

            trainLosses.append(sum(trainBatchLosses) / len(trainBatchLosses))
            validationLosses.append(sum(validationBatchLosses) / len(validationBatchLosses))

            if (i % round(self._epochs / 10) == 0):
                print(f"Progress: {round(i / self._epochs * 100)}%")



        if (calculateValidationLoss):
            # Make a graph with the losses
            plt.plot(trainLosses, color="r" ,label="Training Loss")
            plt.plot(validationLosses, color="g", label="Validation Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Training & Validation Loss over Epochs")
            plt.legend()
            plt.show()


    
    def forward(self, x: torch.Tensor):
        t = self._model(x)

        return t
