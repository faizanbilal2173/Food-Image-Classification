import 'package:flutter_test/flutter_test.dart';
import 'package:food_calorie/api.dart';

void main() {
  test('parses a prediction response', () {
    final p = Prediction.fromJson({
      'model': 'effnet_all', 'food': 'biryani', 'label': 'Biryani', 'confidence': 0.83,
      'serving_desc': '1 plate', 'serving_g': 350, 'kcal': 595, 'kcal_expected': 573.2,
      'kcal_per_100g': 170, 'num_classes': 121,
      'topk': [
        {'food': 'biryani', 'label': 'Biryani', 'prob': 0.83, 'kcal': 595},
        {'food': 'fried_rice', 'label': 'Fried Rice', 'prob': 0.12, 'kcal': 495},
      ],
    });
    expect(p.label, 'Biryani');
    expect(p.topk.length, 2);
    expect(p.kcal, 595.0);
  });
}
