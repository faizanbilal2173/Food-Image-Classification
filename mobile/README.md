# Calorie Estimator: Flutter app (offline)

The CNN runs **on the phone**: no server, no internet. Take a photo or pick one from the
gallery, and the bundled EfficientNet-B0 model (127 dishes, including nihari, haleem, karahi
and biryani) identifies the dish and estimates its calories.

Features:
- Camera and gallery input
- Portion slider (0.25× to 3× a typical serving)
- Tap an alternative to correct a wrong prediction
- Daily calorie log with a goal and progress bar (stored on the device)
- Optional server mode (Settings → turn off "On-device") to use `server.py` instead

## How on-device inference works

```
photo ─► decode + EXIF rotate ─► resize (short side 255) ─► center crop 224 ─► normalize (ImageNet)
      ─► [photo, mirrored photo] ─► ONNX Runtime (model.onnx) ─► average logits ─► softmax
      ─► top-5 dishes ─► calorie table (foods.json) × portion
```

This repeats the Python evaluation pipeline exactly (`src/data.py`, `predict.py`). On a test
photo the phone gave 97.7% where PyTorch gave 97.0%; the small gap comes from image resizing
in Dart.

The model lives in `assets/model.onnx` and the class names and calories in
`assets/foods.json`. Both are created by `export_mobile.py` in the project root.

## Updating the model

After training a new model:

```bash
.venv/bin/python export_mobile.py --ckpt runs/effnet_pk/best.pt
```

Then rebuild the app. The script also prints the comparison below.

Export results for `effnet_pk` (1,500 test images, 127 classes):

| Format | Size | Top-1 | Agrees with PyTorch | CPU latency |
|---|---|---|---|---|
| PyTorch float32 | 16.7 MB | 79.3 % | — | — |
| **ONNX float32 (shipped)** | 16.7 MB | 79.3 % | 100 % | 8.7 ms |
| ONNX float16 | 8.4 MB | 78.5 %* | — | — |
| ONNX int8 (static, any calibration) | 5.0 MB | 17–24 % | — | 3.8 ms |

\* measured on 400 images with the 121-class model, where float32 also scored 78.5 %.

8-bit quantization breaks EfficientNet: its depthwise convolutions and squeeze-and-excitation
layers have activation ranges that 8-bit integers can't represent well. Quantization-aware
training would be needed. Float16 halves the size with no accuracy loss and is the next step
if app size matters.

## Run

```bash
cd mobile && flutter run
```

The iOS simulator has no camera, so use **Gallery** there. Add test photos with
`xcrun simctl addmedia booted photo.jpg`. A real iPhone needs a signing team: open
`ios/Runner.xcworkspace` in Xcode and pick your team under Signing & Capabilities. Minimum iOS
version is 16.0. For Android, run `flutter doctor --android-licenses` once.

### Android APK

```bash
flutter build apk --release --split-per-abi
```

This makes one APK per CPU type in `build/app/outputs/flutter-apk/`. Copies are in `../release/`:

| APK | For | Size |
|---|---|---|
| `CalorieEstimator-1.0.0-arm64-v8a.apk` | Almost all phones from about 2017 on (**use this one**) | 64 MB |
| `CalorieEstimator-1.0.0-armeabi-v7a.apk` | Older 32-bit phones | 53 MB |
| `CalorieEstimator-1.0.0-x86_64.apk` | x86 emulators / Chromebooks | 71 MB |

To install, copy the APK to the phone, open it, and allow "install unknown apps" when asked. Or run
`adb install release/CalorieEstimator-1.0.0-arm64-v8a.apk`. The APK is signed with the debug key,
which works for installing directly. For the Play Store, a release signing key is needed.

`android/app/proguard-rules.pro` keeps ONNX Runtime's Java classes. Release builds shrink code
with R8, and without this rule ONNX Runtime's native library can't find `ai.onnxruntime.TensorInfo`
and the app crashes the first time it classifies a photo.

### iOS build note

ONNX Runtime's CocoaPods packages download from `download.onnxruntime.ai`, which no longer
serves them. `ios/LocalPods/` holds copies of the official `onnxruntime-c` and
`onnxruntime-objc` 1.28.0 specs that fetch the same build from GitHub instead (the
release archive is checked against a pinned SHA-256). The Podfile uses them and
`use_frameworks! :linkage => :static`. If `pod install` fails with an encoding error, run it
with `LANG=en_US.UTF-8`.

## Code

```
lib/classifier.dart     on-device inference: preprocessing, ONNX Runtime, calorie estimate
lib/home_page.dart      camera/gallery, portion, result card, today summary
lib/settings_page.dart  on-device / server switch, server URL, daily goal
lib/log_page.dart       today's meals (swipe to delete)
lib/api.dart            prediction types + optional HTTP client for server.py
lib/store.dart          shared_preferences storage (settings + meal log)
assets/model.onnx       the CNN (from export_mobile.py)
assets/foods.json       class names + calorie table (from export_mobile.py)
```
