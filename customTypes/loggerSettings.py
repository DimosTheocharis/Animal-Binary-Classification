

class LoggerSettings(object):
    def __init__(self, folderPath: str, fileName: str, appendTimestamp: bool = False):
        self.folderPath: str = folderPath
        self.fileName: str = fileName
        self.appendTimestamp: bool = appendTimestamp