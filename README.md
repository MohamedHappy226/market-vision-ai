# Market Vision — Supermarket Product Detection & Classification

A computer vision model that identifies supermarket products from a photo. Given an image it
returns the **exact product** (Granny Smith, Oatly Oat Milk, Vine Tomato…), the **product type**
it belongs to (Apple, Oat Milk, Tomato), and the **aisle** (Fruit, Vegetables, Packages) — served
through a FastAPI backend with an upload-and-predict web UI.

## Stack

- **PyTorch** — model and training (`model.py`, `train.py`)
- **MobileNetV3-Small**, ImageNet-pretrained, fine-tuned on grocery photos
- **Grocery Store Dataset** (Klasson et al.) — 5,421 real photos taken in Swedish supermarkets,
  81 fine-grained products across 43 product types
- **FastAPI** — inference API (`app.py`)
- **Vanilla HTML/CSS/JS** — drag-and-drop UI with a sample gallery and live confidence bars

Inference runs entirely locally on CPU. No external AI APIs.

## Getting started

```bash
pip install -r requirements.txt
```

Download the dataset into `data/grocery.zip` (~118 MB):

```bash
curl -L -o data/grocery.zip https://github.com/marcusklasson/GroceryStoreDataset/archive/refs/heads/master.zip
```

Then train and serve:

```bash
python train.py
uvicorn app:app --reload --port 8000
```

Open <http://localhost:8000>. Drop in a photo of a grocery item, or click one of the sample
thumbnails — those are drawn from the held-out test split, so the model has never seen them.

## How it works

**Two heads, one backbone.** Every photo in the dataset carries two labels: a fine-grained
product (`Granny-Smith`) and a coarser product type (`Apple`). The network shares a MobileNetV3
backbone and splits into two linear heads. It costs almost nothing extra and makes the output far
more useful — when the model can't separate two apple varieties, the coarse head still says
"this is an apple" with high confidence.

**Transfer learning, in two phases.** 2,640 training photos is nowhere near enough to train a
CNN from scratch, and this machine has no GPU. So:

1. Freeze the pretrained backbone and train only the new heads. This is fast, and it stops the
   randomly-initialised head from destroying the pretrained features with huge early gradients.
2. Unfreeze the last four feature blocks and fine-tune everything at a low learning rate. Early
   blocks detect edges and colour blobs that transfer fine from ImageNet; the late blocks are the
   ones that need to learn what a carton of oat milk looks like.

**Augmentation.** Random resized crops, horizontal flips, and colour jitter. Grocery photos vary
wildly in lighting and framing between stores, so colour jitter matters more here than it would
on a clean product catalogue.

## Live demo — no server involved

**<https://market-vision-ten.vercel.app>**

`export_onnx.py` converts the trained weights to ONNX (4.9 MB) and `web/` serves them as a
static site. onnxruntime-web runs the network on the visitor's own machine, so the demo has no
backend, no cold starts, and no upload — the photo never leaves the browser. A classification
takes about 55 ms on a laptop CPU.

The export refuses to ship if the ONNX graph and PyTorch disagree by more than 1e-3 on the
logits, so the browser can't quietly serve different predictions than the API.

```bash
python export_onnx.py
cd web && npm install && npx serve .
```

## API

| Endpoint | Description |
|---|---|
| `POST /api/predict` | Upload an image (`multipart/form-data`, field `file`) → top-5 products + product type |
| `GET /api/metrics` | Accuracy, per-class breakdown, training history, common confusions |
| `GET /api/classes` | The 81 products and their type/aisle mapping |
| `GET /api/samples` | Demo sample manifest |
| `GET /api/samples/{filename}` | Fetch a sample image |
| `GET /api/health` | Health check |

## Honest limitations

- **This is classification, not object detection.** It labels one product per image. The dataset
  ships no bounding boxes, so a model that draws boxes around every item on a shelf can't be
  trained from it — that would need a detection dataset (SKU-110K, or hand-annotated shelf photos)
  and a detector like YOLO or Faster R-CNN.
- **81 products, not "every product in the supermarket."** Extending it means collecting photos
  per new product and retraining.
- **Swedish supermarket photos.** Packaged goods are branded for that market, so the packaged
  classes won't transfer to Egyptian shelves without new data. The fruit and vegetable classes
  generalise much better.
- No model versioning or retraining pipeline — training is a single script.
