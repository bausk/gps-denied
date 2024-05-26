
class BaseInference:
    def infer(self, result):
        raise NotImplementedError()

    def get_title_message(self):
        return self.__class__.__name__

    def get_parameter_message(self):
        return self.__class__.__name__
