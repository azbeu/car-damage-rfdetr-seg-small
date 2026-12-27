# Car Damage Segmentation - RF-DETR Seg Small

Instance segmentation of five types of car damage. Fine-tuned from the COCO-pretrained RF-DETR Seg Small at 576x576. For non-commercial use only.

## Usage

Download `car-damage-rfdetr-seg-small.pth` from the [v1.0 release](https://github.com/azbeu/car-damage-rfdetr-seg-small/releases/tag/v1.0) into the working folder.

```bash
pip install "rfdetr==1.14.0"
```

```python
from PIL import Image
from rfdetr import RFDETR

model = RFDETR.from_checkpoint("car-damage-rfdetr-seg-small.pth")

found = model.predict(Image.open("car.jpg").convert("RGB"), threshold=0.35)
for class_id, score, mask in zip(found.class_id, found.confidence, found.mask):
    print(model.class_names[class_id], round(float(score), 3), int(mask.sum()))
```

## Results

Test split: 1,591 images, 4,881 annotated damages, mixed from the three datasets below.

| | mAP 50:95 | mAP 50 |
|---|---|---|
| Box | 0.346 | 0.510 |
| Mask | 0.285 | 0.484 |

| Class | Box AP 50:95 | Precision | Recall |
|---|---|---|---|
| broken_glass_or_lamp | 0.596 | 0.811 | 0.642 |
| missing_part | 0.457 | 0.694 | 0.587 |
| crack_or_tear | 0.271 | 0.577 | 0.387 |
| dent | 0.204 | 0.609 | 0.316 |
| scratch | 0.203 | 0.548 | 0.263 |

## Training data

14,818 training and 2,027 validation images from:

- [CarDD](https://cardd-ustc.github.io) (Wang, Li and Wu, 2023), property of the PIC Lab, Chinese Academy of Sciences.
- VehiDE (Huynh et al., 2023), CC BY-NC 4.0, for non-commercial research and education.
- [Car Parts and Car Damages](https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/) by Humans in the Loop, CC0 1.0.

The class lists were merged into five classes. Tears and punctures became `crack_or_tear`; broken lamps and shattered glass became `broken_glass_or_lamp`. CarDD flat tires were dropped. No dataset images or annotations are included in this repository.

## Limitations

- The model misses most dents and scratches. Do not use it as the only basis for an inspection, repair or insurance decision.
- The three datasets label damage differently, so class boundaries are inconsistent.
- It does not name the damaged part or estimate repair cost.

## License

CC BY-NC 4.0. Base model: [RF-DETR](https://github.com/roboflow/rf-detr) by Roboflow, Apache 2.0. The terms of the training datasets also apply.

## Citation

```bibtex
@article{CarDD,
  author={Wang, Xinkuang and Li, Wenjing and Wu, Zhongcheng},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  title={CarDD: A New Dataset for Vision-Based Car Damage Detection},
  year={2023}, volume={24}, number={7}, pages={7202-7214},
  doi={10.1109/TITS.2023.3258480}
}

@inproceedings{huynh2023vehide,
  title={VehiDE Dataset: New dataset for Automatic vehicle damage detection in Car insurance},
  author={Huynh, Nhan T. and Tran, Nguyen N. D. and Huynh, Anh T. and Hoang, Van-Dung and Nguyen, Hien D.},
  booktitle={2023 15th International Conference on Knowledge and Systems Engineering (KSE)},
  year={2023}, doi={10.1109/KSE59128.2023.10299490}
}
```
