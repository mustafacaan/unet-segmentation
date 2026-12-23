# Semantic segmentation with U-Net

Deep Learning lab assignment 4. A compact U-Net in Keras is trained for binary segmentation on two problems:

1. **Pedestrians** in street photos (Penn-Fudan dataset)
2. **Liver ultrasound**: one model for the liver and one for the liver mass

**Live app:** https://unet-segmentation-mcan.streamlit.app

In the app you can upload an image or pick a sample test image. It shows the original image, the true mask,
the predicted mask and the overlay, together with Dice, IoU, pixel accuracy, precision and recall. If the
uploaded file is an image of one of the two datasets, its true mask is found automatically. For any other image
you can add your own mask to get the metrics.

## Results on the test images (threshold 0.5)

| Model | Test images | Dice | IoU | Pixel accuracy | Precision | Recall | Mean Dice per image | Mean IoU per image |
|---|---|---|---|---|---|---|---|---|
| Pedestrians | 25 | 0.771 | 0.628 | 0.913 | 0.774 | 0.768 | 0.784 | 0.663 |
| Liver | 110 | 0.891 | 0.803 | 0.959 | 0.895 | 0.886 | 0.870 | 0.784 |
| Liver mass | 110 | 0.637 | 0.467 | 0.978 | 0.613 | 0.663 | 0.476 | 0.394 |

The first five scores are calculated over all test pixels together.

## Data

| Problem | Images | Train / validation / test |
|---|---|---|
| Penn-Fudan pedestrians | 170 | 119 / 26 / 25 |
| Ultrasound, liver | 732 | 512 / 110 / 110 |
| Ultrasound, mass | 735 | 514 / 111 / 110 |

- Images are resized to 128 x 128 with bilinear interpolation, masks with nearest neighbour.
- In Penn-Fudan every person has its own number in the mask. All of them become 1, the background stays 0.
- The liver annotations are polygons in JSON files, they are drawn as filled masks.

## Model and training

U-Net from the lab handout: 32-64-128-256 filters in the encoder, 512 in the bottleneck, transposed convolutions
and skip connections in the decoder, 7,760,097 parameters. Adam, batch size 8,
binary cross-entropy + Dice loss, 30 epochs for pedestrians, 20 for the liver and 20 for the mass.
The training images get a random flip, zoom, brightness and contrast change. The learning rate is 0.001. The mass model
starts from the weights of the liver model with a learning rate of 0.0005, which gave a better result than random weights.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

Training from the beginning:

```
python -m src.download --data ../data
python -m src.train pedestrian --data ../data --epochs 30
python -m src.train liver --data ../data --epochs 20
python -m src.train mass --data ../data --epochs 20 --lr 0.0005 --init models/liver.weights.h5
python -m src.prepare_app_data --data ../data
```

## Files

- `app.py`: Streamlit app
- `src/`: data loading, U-Net, metrics, training
- `models/`: trained weights
- `results/`: metrics, training history and test predictions
- `samples/`: sample test images and the small masks for the app

## References

- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 234-241. https://doi.org/10.1007/978-3-319-24574-4_28
- Penn-Fudan Pedestrian Dataset: https://www.cis.upenn.edu/~jshi/ped_html/
- Annotated Ultrasound Liver Images: https://www.kaggle.com/datasets/orvile/annotated-ultrasound-liver-images-dataset

Mustafa Can, UID 53622, VIZJA University
