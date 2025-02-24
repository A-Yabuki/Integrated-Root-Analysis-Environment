from __future__ import annotations
import json


class JsonModel:
    """
    Base data model for json 
    """
    def __init__(self, **kwargs) -> None:
        """
        Base data model for json
        
        Parameters
        ----------
        kwargs: dict[str, object]
        """
        [setattr(self, key, value) for key, value in kwargs.items()]
    
    def __str__(self) -> str:
        d = self.todict()
        return str(d)
    
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.__dict__})"

    def todict(self) -> dict[str, object]:
        """
        to dictionary
        Returns
        -------
        d: dict[str, object]
            json data in dictionary format.
        """
        d = dict()
        for key, value in self.__dict__.items():
            if isinstance(value, JsonModel):
                d[key] = value.todict()
            else:
                d[key] = value

        return d

    def tofile(self, filepath: str) -> None:
        """
        save data to a json format file
        
        Parameters
        ----------
        filepath: str
        """
        with open(filepath) as f:
            return json.dump(self, f, ensure_ascii=False, indent=2, separators=(",", ":"))

    def tostr(self) -> str:
        """
        save data to a json format string
        
        Returns
        -------
        json_str: str
        """
        return json.dumps(self.todict(), ensure_ascii=False, indent=2, separators=(",", ":"))
    
    @classmethod
    def fromfile(cls, filepath: str) -> JsonModel:
        """
        load data from a json format file
        
        Parameters
        ----------
        filepath: str
        
        Returns
        -------
        self: JsonBase
        """
        with open(filepath) as f:
            return json.load(f, object_hook=lambda x: cls(**x))
    
    @classmethod
    def fromstr(cls, json_str: str) -> JsonModel:
        """
        load data from a json format string
        
        Parameters
        ----------
        json_str: str
            
        Returns
        -------
        self: JsonBase
        """
        return json.loads(json_str, object_hook=lambda x: cls(**x))
