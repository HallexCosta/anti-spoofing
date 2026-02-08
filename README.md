# Anti-Spoofing for TFJS

Simple sequential model trained on real/fake face images from **Kaggle** (1k real + 1k fake).
Quantized **TensorFlow.js Graph Model** weighing just **~800KB**.

- **Input:** cropped face image tensor `[1, 128, 128, 3]`
- **Output:** value `0..1` — higher = more likely real

## Prerequisites

- **Node.js** >= 14 (compatible with Node 22+ via built-in polyfill)
- **pnpm** (or npm/yarn)

## Installation

```bash
git clone https://github.com/hallexcosta/anti-spoofing.git
cd anti-spoofing
pnpm install
```

> If `@tensorflow/tfjs-node` fails to build, rebuild from source:
> ```bash
> pnpm rebuild-tfjs
> ```

## Build

```bash
pnpm build
```

## Usage

### Standalone (cropped face image)

```bash
node dist/anti-spoofing.js <image-path>
```

**Example with a real face:**

```bash
node dist/anti-spoofing.js real.jpg
```

```
INFO:  Loaded model { modelPath: 'file://model/anti-spoofing.json' } tensors: 11
INFO:  Loaded image: real.jpg inputShape: [1536, 2048] outputShape: [1, 128, 128, 3]
DATA:  Real? 0.9444
```

**Example with a fake face:**

```bash
node dist/anti-spoofing.js fake.jpg
```

```
INFO:  Loaded image: fake.jpg inputShape: [1536, 2048] outputShape: [1, 128, 128, 3]
DATA:  Real? 0.5234
```

### With FaceAPI Detector (full images)

For non-cropped images, use the FaceAPI variant which detects the face first:

```bash
node dist/anti-spoofing-with-faceapi.js <image-path>
```

```bash
node dist/anti-spoofing-with-faceapi.js fake.jpg
```

```
FaceAPI with AntiSpoofing
Loading FaceAPI models
Loading Anti-Spoofing model
Loaded image: fake.jpg [1, 1066, 800, 3]
Running FaceAPI detection
Face: 74% confidence Box: [267, 205, 203, 137]
Running Anti-Spoofing detection on cropped image
STATE: Real or Fake? Fake 93%
```

### Development (without build)

```bash
pnpm dev <image-path>
```

## Node.js 22+ Compatibility

The script includes polyfills for `util.isNullOrUndefined` and `util.isArray` which were removed in Node 22. No extra setup is needed — the polyfills are applied automatically at startup.

## Model Architecture

```python
Conv2D(64, (3,3), input_shape=X_train.shape[1:])
MaxPooling2D(pool_size=(2,2))
Activation("relu")
Conv2D(32, (3,3))
MaxPooling2D(pool_size=(2,2))
Activation("relu")
Conv2D(16, (3,3))
MaxPooling2D(pool_size=(2,2))
Activation("relu")
Flatten()
Dense(128, kernel_regularizer="l2")
Activation("relu")
Dropout(0.12)
Dense(1)
Activation("sigmoid")
compile(loss="binary_crossentropy", optimizer=Adam(lr=0.001), metrics=["accuracy"])
```

Training notebook: [anti-spoofing.ipynb](anti-spoofing.ipynb)

## Credits

- [Training data — Kaggle Real and Fake Face Detection](https://www.kaggle.com/ciplab/real-and-fake-face-detection)
- [Model definition — Kaggle Fake Face Detection](https://www.kaggle.com/anku420/fake-face-detection/)
- Original project by [vladmandic](https://github.com/vladmandic)
