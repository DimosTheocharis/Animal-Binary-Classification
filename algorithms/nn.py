import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

class BaseNeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

    def __str__(self):
        return super().__str__() + f"\nEpochs = {self._epochs}" + f"\nLearning rate = {self._learningRate}" + f"\nBatch size = {self._batchSize}" + f"\nWeight decay = {self._weightDecay}"
    
    def test(self, xTest: torch.Tensor, yTest: torch.Tensor) -> float:
        '''
            Feeds the {xTest} data into the trained network and calculates the loss by comparing the target {yTest} with the
            output of the network. \n
            @returns: the loss
        '''
        # Turn-off back propagation
        self.eval()
        with torch.no_grad():
            yEvaluation = self._model(xTest)
            criterion: torch.nn.HingeEmbeddingLoss = torch.nn.HingeEmbeddingLoss()

            loss: torch.Tensor = criterion(yEvaluation, yTest)
            return loss.item()
        


    def testAndMeasureAccuracy(self, xTest: torch.Tensor, yTest: torch.Tensor) -> torch.Tensor:
        '''
            Feeds the {xTest} data into the trained network in order to compute the raw logits. 
            Then it transforms the negative raw logits into -1, and the positive ones into 1
            After that it compares the result with {yTest} which contains the real targets
            and calculates the accuracy of the model 
        '''
        # Turn-off back propagation
        self.eval()
        with torch.no_grad():
            yEvaluation: torch.Tensor = nn.functional.sigmoid(self._model(xTest))

            # Remove the second dimension of the predictions. Currently it has the shape: [[1], [-1], ...]
            yEvaluation = yEvaluation.squeeze()

            
            yEvaluation[yEvaluation <= 0.5] = 0
            yEvaluation[yEvaluation > 0.5] = 1

            print("////////////////////////////////////")
            print(yEvaluation[:20])
            print(yTest[:20])
            print("////////////////////////////////////")

            # Get the number of data points that consist the test set {xTest}
            multitude: int = xTest.shape[0]

            # Find out how many predictions where correct
            correctPredictions: int = (yEvaluation == yTest).sum().item()

            accuracy: float = correctPredictions / multitude

            print(f"ACCURACY: {accuracy}")
            print(f"ACCURACY: {accuracy_score(yTest.numpy(), yEvaluation.numpy())}")

            return accuracy