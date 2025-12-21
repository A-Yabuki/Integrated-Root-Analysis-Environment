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
        for key, value in kwargs.items():
            try:
                attr_type = type(getattr(self, key))
            except AttributeError:
                raise AttributeError(f"Class {self.__class__.__name__} has no attribute '{key}'")

            if issubclass(attr_type, JsonModel):
                if isinstance(value, dict):
                    value = attr_type.from_dict(value)

                elif isinstance(value, list) and all(isinstance(v, dict) for v in value):
                    value = [attr_type.from_dict(v) for v in value]
            
            setattr(self, key, value)
    
    def __str__(self) -> str:
        d = self.todict()
        return str(d)
    
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.__dict__})"

    def todict(self) -> dict[str, object]:
        """
        encode to a dictionary

        Returns
        -------
        d: dict[str, object]
            json data in dictionary format.
        """
        d = dict()
        for key, value in self.__dict__.items():
            if isinstance(value, JsonModel):
                d[key] = value.todict()
            elif isinstance(value, list) and all(isinstance(v, JsonModel) for v in value):
                d[key] = [v.todict() for v in value]
            else:
                d[key] = value

        return d

    def tostr(self) -> str:
        """
        encode to a json format string
        
        Returns
        -------
        json_str: str
        """
        return json.dumps(self.todict(), ensure_ascii=False, indent=2, separators=(",", ":"))

    def tofile(self, filepath: str) -> None:
        """
        encode and save to a json format file
        
        Parameters
        ----------
        filepath: str
        """
        with open(filepath, "+wt") as f:
            return json.dump(self.todict(), f, ensure_ascii=False, indent=2, separators=(",", ":"))
    
    @classmethod
    def from_dict(cls, dict_obj: dict[str, object]) -> JsonModel:
        """
        decode from a dictionary

        Parameters
        ----------
        dict_obj: dict[str, object]

        Returns
        -------
        self: JsonModel
        """
        dict_obj = dict(dict_obj)  # make a copy to avoid modifying the original
        return cls(**dict_obj)
    
    @classmethod
    def fromstr(cls, json_str: str) -> JsonModel:
        """
        decode from a json format string
        
        Parameters
        ----------
        json_str: str
            
        Returns
        -------
        self: JsonModel
        """
        d = json.loads(json_str, object_hook=lambda x: cls.from_dict(x))
        return cls.from_dict(d)

    @classmethod
    def fromfile(cls, filepath: str) -> JsonModel:
        """
        decode from a json format file
        
        Parameters
        ----------
        filepath: str
        
        Returns
        -------
        self: JsonModel
        """
        with open(filepath, "rt") as f:
            d = json.load(f)
            return cls.from_dict(d)
