"""Top-1 agreement between the exported ONNX model and the PyTorch model on the test images.
Runs on any CPU (laptop or the Pi). Reads the PyTorch predictions.csv of the SAME run the ONNX file was exported from.

  python onnx_agreement.py --onnx model.onnx --pred runs/<run>/predictions.csv \
      --class_names runs/<run>/class_names.json --data_root data/pearl_millet_cls --src src

predictions.csv columns (written by 11_evaluate_cls.py): sample_id, true, pred, p_<class>...
Preprocessing reproduces asasan.data.augment.eval_transforms exactly:
  cv2.imread -> BGR2RGB -> cv2.resize(224, INTER_LINEAR) -> /255 -> ImageNet mean/std -> CHW.
If the Pi benchmark used a different preprocessing, use that one instead.
"""
import argparse, json, os, sys
import cv2, numpy as np, pandas as pd, onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def prep(path, size=224):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


ap = argparse.ArgumentParser()
ap.add_argument('--onnx', required=True); ap.add_argument('--pred', required=True)
ap.add_argument('--class_names', required=True); ap.add_argument('--data_root', required=True)
ap.add_argument('--img_size', type=int, default=224)
ap.add_argument('--src', default='src', help='path to the repo src/ folder (contains asasan)')
a = ap.parse_args()

sys.path.insert(0, a.src)
from asasan.data.classification import index_classification   # same ids as predictions.csv
path_of = {r.sample_id: r.image_path for r in index_classification(a.data_root)[0]}

names = json.load(open(a.class_names))
df = pd.read_csv(a.pred)
sess = ort.InferenceSession(a.onnx, providers=['CPUExecutionProvider']); inp = sess.get_inputs()[0].name

onnx_pred = []
for sid in df['sample_id']:
    out = sess.run(None, {inp: prep(path_of[sid], a.img_size)})[0]
    onnx_pred.append(names[int(np.argmax(out.reshape(-1)[:len(names)]))])
df['onnx_pred'] = onnx_pred

agree = int((df['onnx_pred'] == df['pred']).sum()); n = len(df)
print(f'test images: {n}')
print(f'top-1 agreement ONNX vs PyTorch: {agree}/{n} ({100 * agree / n:.2f}%)')
print(f'PyTorch accuracy: {100 * (df["pred"] == df["true"]).mean():.2f}%')
print(f'ONNX accuracy:    {100 * (df["onnx_pred"] == df["true"]).mean():.2f}%')
dis = df[df['onnx_pred'] != df['pred']]
if len(dis):
    print('\ndisagreements:'); print(dis[['sample_id', 'true', 'pred', 'onnx_pred']].to_string(index=False))
df.to_csv(os.path.splitext(a.pred)[0] + '_onnx_agreement.csv', index=False)
