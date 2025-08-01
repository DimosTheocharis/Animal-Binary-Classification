from typing import List
from datetime import datetime
import os


class Logger(object):
    '''
        This class is responsible for writing the outputs of the algorithms and other 
        important information at logger files. The {fileName} should NOT contain any extension
        because the data will be logged in .txt files!
    '''
    def __init__(self, folderPath: str, fileName: str, appendTimestamp: bool = True):
        self.logging: bool = True

        if not os.path.exists(folderPath):
            os.makedirs(folderPath)

        if (appendTimestamp):
            self.__filePath: str = folderPath + "/" + fileName + " " + datetime.now().strftime("%Y-%m-%d %H.%M") + ".txt"
        else:
            self.__filePath: str = folderPath + "/" + fileName + ".txt"
        
    def logData(self, messages: List[str], printToConsole: bool = True) -> None:
        '''
            Logs data to the {self.__filePath}
            @messages: List[str] -> The data that i want to log into logger files.
            @printToConsole: bool -> Whether or not i want to log the data also to the console
        '''
        if (self.logging):
            with open(self.__filePath, "a") as file:
                file.write("\n")
                file.writelines(messages)
                file.write("\n")

        if (printToConsole):
            print("")
            print(f"File: {self.__filePath}")
            print(" ".join(messages))
            print("")

