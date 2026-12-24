# DoodleNet: a doodle recognizer in your browser

A small CNN I trained in PyTorch on 10 classes of Google's Quick, Draw! data, exported to ONNX and run client-side with onnxruntime-web. No server.

**Live demo:** https://deep0104.github.io/doodlenet/

## Results
- **97.8%** accuracy on 12,000 held-out test images
- 96,000 training and 12,000 validation images
- Model file under 1 MB

Test images come from the same dataset, so drawings made with a mouse may score lower.

## Retrain
```bash
pip install -r training/requirements.txt
python training/train.py
```

## Try locally
```bash
python -m http.server 8000 -d docs
```

Data: [Quick, Draw! by Google](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0.
