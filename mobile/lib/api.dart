import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

/// One candidate dish in the model's top-k.
class Candidate {
  final String food;
  final String label;
  final double prob;
  final double kcal;

  Candidate({
    required this.food,
    required this.label,
    required this.prob,
    required this.kcal,
  });

  Candidate.fromJson(Map<String, dynamic> j)
    : food = j['food'],
      label = j['label'],
      prob = (j['prob'] as num).toDouble(),
      kcal = (j['kcal'] as num).toDouble();
}

/// Response of POST /api/predict.
class Prediction {
  final String model;
  final String food;
  final String label;
  final double confidence;
  final String servingDesc;
  final double servingG;
  final double kcal;
  final double kcalExpected;
  final double kcalPer100g;
  final int numClasses;
  final List<Candidate> topk;

  Prediction({
    required this.model,
    required this.food,
    required this.label,
    required this.confidence,
    required this.servingDesc,
    required this.servingG,
    required this.kcal,
    required this.kcalExpected,
    required this.kcalPer100g,
    required this.numClasses,
    required this.topk,
  });

  Prediction.fromJson(Map<String, dynamic> j)
    : model = j['model'],
      food = j['food'],
      label = j['label'],
      confidence = (j['confidence'] as num).toDouble(),
      servingDesc = j['serving_desc'],
      servingG = (j['serving_g'] as num).toDouble(),
      kcal = (j['kcal'] as num).toDouble(),
      kcalExpected = (j['kcal_expected'] as num).toDouble(),
      kcalPer100g = (j['kcal_per_100g'] as num).toDouble(),
      numClasses = j['num_classes'],
      topk = (j['topk'] as List).map((e) => Candidate.fromJson(e)).toList();
}

class ModelInfo {
  final String name;
  final String? arch;
  final int? numClasses;
  final double? testAcc;

  ModelInfo.fromJson(Map<String, dynamic> j)
    : name = j['name'],
      arch = j['arch'],
      numClasses = j['num_classes'],
      testAcc = (j['test_acc'] as num?)?.toDouble();

  String get title {
    final acc = testAcc != null
        ? ' · ${(testAcc! * 100).toStringAsFixed(1)}%'
        : '';
    return '$name (${numClasses ?? '?'} dishes$acc)';
  }
}

class ApiException implements Exception {
  final String message;
  ApiException(this.message);
  @override
  String toString() => message;
}

/// Talks to the FastAPI server in server.py.
class FoodApi {
  final String baseUrl;
  FoodApi(String url) : baseUrl = url.replaceAll(RegExp(r'/+$'), '');

  Future<(List<ModelInfo>, String?)> models() async {
    final res = await _guard(
      () => http
          .get(Uri.parse('$baseUrl/api/models'))
          .timeout(const Duration(seconds: 8)),
    );
    final j = jsonDecode(res.body) as Map<String, dynamic>;
    final list = (j['models'] as List)
        .map((e) => ModelInfo.fromJson(e))
        .toList();
    return (list, j['default'] as String?);
  }

  Future<Prediction> predict(
    File image, {
    double portion = 1.0,
    String? model,
  }) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/api/predict'))
      ..fields['portion'] = portion.toString()
      ..files.add(
        await http.MultipartFile.fromPath(
          'image',
          image.path,
          filename: 'photo.jpg',
        ),
      );
    if (model != null) req.fields['model'] = model;
    final res = await _guard(
      () async => http.Response.fromStream(
        await req.send().timeout(const Duration(seconds: 60)),
      ),
    );
    return Prediction.fromJson(jsonDecode(res.body));
  }

  Future<http.Response> _guard(Future<http.Response> Function() call) async {
    http.Response res;
    try {
      res = await call();
    } on SocketException {
      throw ApiException(
        'Cannot reach the server at $baseUrl. Is server.py running, and is the address right (Settings)?',
      );
    } on Exception catch (e) {
      throw ApiException('Request failed: $e');
    }
    if (res.statusCode != 200) {
      String detail = res.body;
      try {
        detail = jsonDecode(res.body)['detail'].toString();
      } catch (_) {}
      throw ApiException('Server error ${res.statusCode}: $detail');
    }
    return res;
  }
}
