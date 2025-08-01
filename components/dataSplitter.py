import torch

class DataSplitter():

    @staticmethod
    def split(
        dataSet: torch.Tensor,
        subsetLengths: list[int]
    ) -> torch.Tensor:
        '''
            Splits the given {dataset} to subsets with the provided {subsetLengths}
            For example: \n
            dataSet = [a, b, c, d, e] \n
            subsetLengths = [2, 2, 1] \n
            result = [[a, b], [c, d], e]
        '''
        if (dataSet.shape[0] != sum(subsetLengths)):
            raise ValueError(f"The sum of each subset's length ({sum(subsetLengths)}) should be equal with the size of the dataset ({dataSet.shape[0]})")
        
        subsets = []
        currentIndex = 0
        for length in subsetLengths:
            subsets.append(dataSet[currentIndex : currentIndex + length])
            currentIndex = currentIndex + length

        return subsets