from algorithms.cnn import ConvolutionalNeuralNetwork
from customTypes.neuralNetworkTypes import LayerType, ActivationFunction

class Models():
    defaultConvolutionalParameters = {
        "kernelSize": 3,
        "stride": 1,
        "padding": 1
    }

    defaultPoolingParameters = {
        "kernelSize": 2,
        "stride": 2
    }

    defaultLearningRate = 0.001
    defaultEpochs = 30
    defaultBatchSize = 64
    
    @classmethod
    def mediumModel(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 32,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x32
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 8x8x32
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 2048,
                    "outFeatures": 512,
                    "activationFunction": ActivationFunction.ReLU
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 512,
                    "outFeatures": 1,
                    "activationFunction": None
                }
            ],
            epochs=cls.defaultEpochs,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": "Medium model",
            "description": "2 Convolutional layers and 2 Linear layers.",
            "id": 1,
            "model": model
        }

        
    @classmethod
    def smallModel(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 16x16x16
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 4096,
                    "outFeatures": 1,
                    "activationFunction": None
                },
            ],
            epochs=cls.defaultEpochs,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize,
        )

        return {
            "name": "Small model",
            "description": "1 Convolutional layer and 1 Linear layer.",
            "id": 2,
            "model": model
        }
    


    @classmethod
    def largeModel(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 32,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x32
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 8x8x32
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 32,
                    "outChannels": 64,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 8x8x64
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 4x4x64
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 1024,
                    "outFeatures": 512,
                    "activationFunction": ActivationFunction.ReLU
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 512,
                    "outFeatures": 128,
                    "activationFunction": ActivationFunction.ReLU
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 128,
                    "outFeatures": 1,
                    "activationFunction": None
                }
            ],
            epochs=cls.defaultEpochs,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": "Large model",
            "description": "3 Convolutional layers and 3 Linear layers.",
            "id": 3,
            "model": model
        }
    

    @classmethod
    def largeModelWithOneLinearLayer(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 32,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x32
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 8x8x32
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 32,
                    "outChannels": 64,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 8x8x64
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 4x4x64
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 1024,
                    "outFeatures": 1,
                    "activationFunction": None
                }
            ],
            epochs=cls.defaultEpochs,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": "Large model with one linear layer",
            "description": "3 Convolutional layers and 1 Linear layer.",
            "id": 4,
            "model": model
        }


    @classmethod
    def mediumModelWithOneLinearLayer(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 32,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x32
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 8x8x32
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 2048,
                    "outFeatures": 1,
                    "activationFunction": None
                }
            ],
            epochs=cls.defaultEpochs,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": "Medium model with one linear layer",
            "description": "2 Convolutional layers and 1 Linear layer.",
            "id": 5,
            "model": model
        }
    

    @classmethod
    def mediumModelWithOneLinearLayerAndDropoutLayers(cls):
        
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 32,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x32
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 8x8x32
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 2048,
                    "outFeatures": 1,
                    "activationFunction": None
                }
            ],
            epochs=100,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": "Medium model with 1L, 2D",
            "description": "2 Convolutional layers, 1 Linear layer, 2 Dropout layers.",
            "id": 6,
            "model": model
        }
    

    @classmethod
    def largeModelWithOneLinearLayerAndDropoutLayers(cls):

        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 32,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x32
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 8x8x32
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 32,
                    "outChannels": 64,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 8x8x64
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 4x4x64
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 1024,
                    "outFeatures": 1,
                    "activationFunction": None
                }
            ],
            epochs=50,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": f"Large model with 1L, 3D, {model._epochs}e",
            "description": "3 Convolutional layers, 1 Linear layer, 3 Dropout layers",
            "id": 7,
            "model": model
        }
    

    @classmethod
    def typeOfAlexNet(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 64,
                    "kernelSize": 5,
                    "stride": 1,
                    "padding": 0,
                    "activationFunction": ActivationFunction.ReLU
                },
                # 28x28x64
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 14x14x64
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 14x14x64
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 64,
                    "outChannels": 128,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 14x14x128
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 128,
                    "outChannels": 128,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 14x14x128
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": cls.defaultPoolingParameters["kernelSize"],
                    "stride": cls.defaultPoolingParameters["stride"]
                },
                # 7x7x128
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 6272,
                    "outFeatures": 1024,
                    "activationFunction": ActivationFunction.ReLU
                },
                {
                    "type": LayerType.Dropout,
                    "rate": 0.5
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 1024,
                    "outFeatures": 1,
                    "activationFunction": None
                }
            ],
            epochs=23,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": f"Alex net, with 3C, 2L, 2D {model._epochs}e",
            "description": "3 Convolutional layers, 2 Linear layerS, 2 Dropout layers",
            "id": 8,
            "model": model
        }
    
    @classmethod
    def upDownModel(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x8
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 16x16x8
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 16x16x8
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 8,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x8
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 8x8x8
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 512,
                    "outFeatures": 1,
                    "activationFunction": None
                },
            ],
            epochs=10,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": f"Up-down model, with 4C, 1L, 2D {model._epochs}e",
            "description": "2x 2 consecutive Convolutional layers followed by 1 MaxPool layer and 1 Dropout layer. 1 Linear layer",
            "id": 9,
            "model": model
        }
    

    @classmethod
    def bigUpDownModel(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x8
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 16x16x8
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 16x16x8
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 8,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x8
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 8x8x8
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 8x8x8
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 8,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 8x8x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 8x8x8
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 4x4x8
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 4x4x8
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 128,
                    "outFeatures": 1,
                    "activationFunction": None
                },
            ],
            epochs=150,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": f"Big Up-down model, with 6C, 1L, 3D {model._epochs}e",
            "description": "3x 2 consecutive Convolutional layers followed by 1 MaxPool layer and 1 Dropout layer. 1 Linear layer",
            "id": 10,
            "model": model
        }
    

    @classmethod
    def downUpModel(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x8
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 8,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 16x16x16
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x8
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 8,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x16
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 8x8x16
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 1024,
                    "outFeatures": 1,
                    "activationFunction": None
                },
            ],
            epochs=120,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": f"Down-up model, with 4C, 1L, 2D {model._epochs}e",
            "description": "2x 2 consecutive Convolutional layers followed by 1 MaxPool layer and 1 Dropout layer. 1 Linear layer",
            "id": 11,
            "model": model
        }



    @classmethod
    def pyramid(cls):
        model = ConvolutionalNeuralNetwork(
            layers=[
                # 32x32x3
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 3,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x8
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 8,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 32,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 32x32x32
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 16x16x32
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 16x16x32
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 32,
                    "outChannels": 16,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x16
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 16,
                    "outChannels": 8,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x8
                {
                    "type": LayerType.Convolutional,
                    "inChannels": 8,
                    "outChannels": 3,
                    "kernelSize": cls.defaultConvolutionalParameters["kernelSize"],
                    "stride": cls.defaultConvolutionalParameters["stride"],
                    "padding": cls.defaultConvolutionalParameters["padding"],
                    "activationFunction": ActivationFunction.ReLU
                },
                # 16x16x3
                {
                    "type": LayerType.MaxPooling,
                    "kernelSize": 2,
                    "stride": 2
                },
                # 8x8x3
                {
                    "type": LayerType.Dropout,
                    "rate": 0.25
                },
                # 8x8x3
                {
                    "type": LayerType.Flatten
                },
                {
                    "type": LayerType.Linear,
                    "inFeatures": 192,
                    "outFeatures": 1,
                    "activationFunction": None
                },
            ],
            epochs=120,   
            learningRate=cls.defaultLearningRate,
            batchSize=cls.defaultBatchSize
        )
    
        return {
            "name": f"Pyramid model (3steps), with 6C, 1L, 2D {model._epochs}e",
            "description": "Applies 3x Convolutional layers that increase filters to 8-16-32 followed by 1 MaxPool layer and 1 Dropout layer. After that, there are 3 consecutive Convolutional layers that decrease filters to 16-8-3. 1 Linear layer in the end",
            "id": 12,
            "model": model
        }