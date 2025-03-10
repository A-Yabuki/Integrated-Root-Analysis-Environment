class _MetaSingleton(type):

    __instances = {}

    def __call__(cls, *args, **kwargs):

        if cls not in cls.__instances:
            cls.__instances[cls] = super().__call__(*args, **kwargs)

        return cls.__instances[cls]


class Singleton(metaclass=_MetaSingleton):
    """
    This class represents Singleton pattern.
    All classes inheriting this becomes singleton.     
    """
    pass
