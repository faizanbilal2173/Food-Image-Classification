import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;

import 'api.dart';

/// Dish metadata bundled in assets/foods.json (exported by export_mobile.py).
class FoodClass {
  final String food;
  final String label;
  final double kcalPer100g;
  final double servingG;
  final String servingDesc;

  FoodClass.fromJson(Map<String, dynamic> j)
    : food = j['food'],
      label = j['label'],
      kcalPer100g = (j['kcal_per_100g'] as num).toDouble(),
      servingG = (j['serving_g'] as num).toDouble(),
      servingDesc = j['serving_desc'];

  double get kcalPerServing => kcalPer100g * servingG / 100;
}

/// Runs the CNN on the phone with ONNX Runtime: no server, no internet.
class OnDeviceClassifier {
  OnDeviceClassifier._(
    this._session,
    this.classes,
    this.modelName,
    this.precision,
    this._imgSize,
    this._resize,
    this._mean,
    this._std,
  );

  final OrtSession _session;
  final List<FoodClass> classes;
  final String modelName;
  final String precision;
  final int _imgSize;
  final int _resize;
  final List<double> _mean;
  final List<double> _std;

  static Future<OnDeviceClassifier>? _instance;

  /// Loads the model once and reuses it.
  static Future<OnDeviceClassifier> load() => _instance ??= _load();

  static Future<OnDeviceClassifier> _load() async {
    final meta =
        jsonDecode(await rootBundle.loadString('assets/foods.json'))
            as Map<String, dynamic>;
    final session = await OnnxRuntime().createSessionFromAsset(
      'assets/model.onnx',
    );
    return OnDeviceClassifier._(
      session,
      (meta['classes'] as List).map((e) => FoodClass.fromJson(e)).toList(),
      meta['model'],
      meta['precision'],
      meta['img_size'],
      meta['resize'],
      (meta['mean'] as List).map((e) => (e as num).toDouble()).toList(),
      (meta['std'] as List).map((e) => (e as num).toDouble()).toList(),
    );
  }

  Future<Prediction> predict(
    File image, {
    double portion = 1.0,
    int k = 5,
  }) async {
    // Decoding and resizing a 12 MP photo is slow: do it off the UI thread.
    final bytes = await image.readAsBytes();
    final input = await compute(
      _preprocess,
      _PreArgs(bytes, _imgSize, _resize, _mean, _std),
    );

    // Batch of 2: the photo and its mirror image (test-time augmentation, as in predict.py).
    final tensor = await OrtValue.fromList(input, [2, 3, _imgSize, _imgSize]);
    final outputs = await _session.run({'input': tensor});
    final logits = (await outputs['logits']!.asFlattenedList())
        .map((e) => (e as num).toDouble())
        .toList();
    await tensor.dispose();
    for (final v in outputs.values) {
      await v.dispose();
    }

    final n = classes.length;
    final avg = List<double>.generate(
      n,
      (i) => (logits[i] + logits[n + i]) / 2,
    );
    final probs = _softmax(avg);
    return _estimate(probs, portion, k);
  }

  Prediction _estimate(List<double> probs, double portion, int k) {
    final order = List<int>.generate(probs.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));
    final top = classes[order.first];
    double expected = 0;
    for (var i = 0; i < probs.length; i++) {
      expected += probs[i] * classes[i].kcalPerServing;
    }
    return Prediction(
      model: '$modelName · on-device ($precision)',
      food: top.food,
      label: top.label,
      confidence: probs[order.first],
      servingDesc: top.servingDesc,
      servingG: top.servingG * portion,
      kcal: top.kcalPerServing * portion,
      kcalExpected: expected * portion,
      kcalPer100g: top.kcalPer100g,
      numClasses: classes.length,
      topk: order
          .take(k)
          .map(
            (i) => Candidate(
              food: classes[i].food,
              label: classes[i].label,
              prob: probs[i],
              kcal: classes[i].kcalPerServing * portion,
            ),
          )
          .toList(),
    );
  }

  static List<double> _softmax(List<double> x) {
    final m = x.reduce(math.max);
    final e = x.map((v) => math.exp(v - m)).toList();
    final s = e.fold<double>(0, (a, b) => a + b);
    return e.map((v) => v / s).toList();
  }
}

class _PreArgs {
  final Uint8List bytes;
  final int size;
  final int resize;
  final List<double> mean;
  final List<double> std;
  _PreArgs(this.bytes, this.size, this.resize, this.mean, this.std);
}

/// Same as the eval transform in src/data.py: Resize(shortest side = 255) ->
/// CenterCrop(224) -> ToTensor -> Normalize(ImageNet). Returns 2 images (original
/// + horizontal flip) in NCHW float32 layout.
Float32List _preprocess(_PreArgs a) {
  var im = img.decodeImage(a.bytes);
  if (im == null) throw const FormatException('Could not decode image');
  im = img.bakeOrientation(im); // respect EXIF rotation from phone cameras

  final scale = a.resize / math.min(im.width, im.height);
  final w = (im.width * scale).round(), h = (im.height * scale).round();
  // "average" approximates the anti-aliased downscaling torchvision/PIL uses.
  im = img.copyResize(
    im,
    width: w,
    height: h,
    interpolation: scale < 1
        ? img.Interpolation.average
        : img.Interpolation.linear,
  );
  final left = ((w - a.size) / 2).round(), top = ((h - a.size) / 2).round();
  im = img.copyCrop(im, x: left, y: top, width: a.size, height: a.size);

  final plane = a.size * a.size;
  final out = Float32List(2 * 3 * plane);
  for (var y = 0; y < a.size; y++) {
    for (var x = 0; x < a.size; x++) {
      final p = im.getPixel(x, y);
      final rgb = [p.r / 255.0, p.g / 255.0, p.b / 255.0];
      for (var c = 0; c < 3; c++) {
        final v = (rgb[c] - a.mean[c]) / a.std[c];
        out[c * plane + y * a.size + x] = v; // original
        out[3 * plane + c * plane + y * a.size + (a.size - 1 - x)] =
            v; // mirrored
      }
    }
  }
  return out;
}
