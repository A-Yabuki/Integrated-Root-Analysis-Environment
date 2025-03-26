import typing
import numpy as np
import numpy.typing as npt
import torch
import torchvision.transforms as tf
from torchvision.transforms import v2 as v2


class SemanticSegmentationDataTransform:
    def __init__(
            self,
            input_size: int | typing.Sequence[int],
            color_mean: float | npt.NDArray[np.float32],
            std: float | npt.NDArray[np.float32]
    ) -> None:
        """
        Data transform for semantic segmentation task
        Parameters
        ----------
        input_size: int | Sequence[int]
            input image size
        color_mean: int | npt.NDArray[np.float32]
            mean value of each channels of the input image.
        std: int | npt.NDArray[np.float32]
            standard deviation value of each channels of the input image.
        """
        color_mean = torch.from_numpy(color_mean)
        std = torch.from_numpy(std)

        self._common_transforms = v2.Compose([
            v2.RandomRotation(
                degrees=(-5, 5),
                interpolation=tf.InterpolationMode.NEAREST,
                expand=False,
            ),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomResizedCrop(
                size=input_size,
                scale=(0.75, 1.25),
                interpolation=tf.InterpolationMode.NEAREST,
                antialias=True,
            ),
        ])

        # v2.ToTensor will be deprecated,
        # so should use ToImage and ToDtype.
        self._image_transforms = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(color_mean, std, inplace=False),
            v2.RandomEqualize(p=0.2),
            v2.ColorJitter(brightness=0.5, contrast=0.1, saturation=0.1, hue=0.1),
            v2.ElasticTransform(),
            v2.GaussianBlur(kernel_size=3, sigma=(0.1, 3)),
            v2.RandomAdjustSharpness(sharpness_factor=2.0, p=0.1),
        ])

        self._label_transforms = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.long, scale=False)  # must not scale class values.
        ])

    def __call__(
            self,
            img: npt.NDArray[np.uint8],
            lbl: npt.NDArray[np.uint8]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply image transform
        Parameters
        ----------
        img: npt.NDArray[np.uint8]
            image data
        lbl: npt.NDArray[np.uint8]
            label data

        Returns
        -------
        (img, lbl): tuple[torch.Tensor[torch.float32], torch.Tensor[torch.int64]]
            the pair of image and label.
        """
        if lbl.ndim == 2:
            lbl = np.reshape(lbl, (lbl.shape[0], lbl.shape[1], 1))

        img = self._image_transforms(img)
        lbl = self._label_transforms(lbl)
        img, lbl = self._common_transforms(img, lbl)
        return img, torch.squeeze(lbl, (0, 1))


class ImageClassificationDataTransform:
    def __init__(
            self,
            input_size: int | typing.Sequence[int],
            color_mean: float | npt.NDArray[np.float32],
            std: float | npt.NDArray[np.float32]
    ) -> None:
        """
        Data transform for image classification task
        Parameters
        ----------
        input_size: int | Sequence[int]
            input image size
        color_mean: int | npt.NDArray[np.float32]"
            mean value of each channels of the input image.
        """
        
        color_mean = torch.from_numpy(color_mean)
        std = torch.from_numpy(std)

        self._common_transforms = v2.Compose([
            v2.RandomRotation(
                degrees=(-5, 5),
                interpolation=tf.InterpolationMode.BILINEAR,
                expand=False,
            ),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomResizedCrop(
                size=input_size,
                scale=(0.75, 1.25),
                interpolation=tf.InterpolationMode.BILINEAR,
                antialias=True,
            ),
        ])

        self._image_transforms = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(color_mean, std, inplace=False),
            v2.RandomEqualize(p=0.2),
            v2.ColorJitter(brightness=0.5, contrast=0.1, saturation=0.1, hue=0.1),
            v2.ElasticTransform(),
            v2.GaussianBlur(kernel_size=3, sigma=(0.1, 3)),
            v2.RandomAdjustSharpness(sharpness_factor=2.0, p=0.1),
        ])
    
    def __call__(self, img: npt.NDArray[np.uint8]) -> torch.Tensor:
        """"
        Apply image transform
        Parameters
        ----------
        img: npt.NDArray[np.uint8]
            image data
        
        Returns
        -------
        img: torch.Tensor[torch.float32]
            transformed image
        """
        img = self._image_transforms(img)
        img = self._common_transforms(img)
        return img
