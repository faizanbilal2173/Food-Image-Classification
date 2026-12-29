import 'package:flutter/material.dart';

import 'home_page.dart';
import 'store.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final store = await Store.open();
  runApp(FoodCalorieApp(store: store));
}

class FoodCalorieApp extends StatelessWidget {
  final Store store;
  const FoodCalorieApp({super.key, required this.store});

  @override
  Widget build(BuildContext context) {
    const seed = Color(0xFFD9480F);
    return MaterialApp(
      title: 'Food Calorie Estimator',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: seed,
        useMaterial3: true,
        brightness: Brightness.light,
      ),
      darkTheme: ThemeData(
        colorSchemeSeed: seed,
        useMaterial3: true,
        brightness: Brightness.dark,
      ),
      home: HomePage(store: store),
    );
  }
}
