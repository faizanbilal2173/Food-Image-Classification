import 'dart:convert';
import 'dart:io' show Platform;

import 'package:shared_preferences/shared_preferences.dart';

/// A meal the user added to today's log.
class LogEntry {
  final String label;
  final double kcal;
  final double portion;
  final DateTime time;

  LogEntry(this.label, this.kcal, this.portion, this.time);

  Map<String, dynamic> toJson() => {
    'label': label,
    'kcal': kcal,
    'portion': portion,
    'time': time.toIso8601String(),
  };

  LogEntry.fromJson(Map<String, dynamic> j)
    : label = j['label'],
      kcal = (j['kcal'] as num).toDouble(),
      portion = (j['portion'] as num).toDouble(),
      time = DateTime.parse(j['time']);
}

/// Persists the server address, chosen model, and the meal log on the device.
class Store {
  static const _kServer = 'server_url';
  static const _kModel = 'model';
  static const _kLog = 'meal_log';
  static const _kGoal = 'daily_goal';
  static const _kOffline = 'offline';

  final SharedPreferences _p;
  Store._(this._p);

  static Future<Store> open() async =>
      Store._(await SharedPreferences.getInstance());

  /// iOS simulator shares the Mac's localhost; the Android emulator reaches it at 10.0.2.2.
  static String get defaultServer =>
      Platform.isAndroid ? 'http://10.0.2.2:8000' : 'http://localhost:8000';

  String get serverUrl => _p.getString(_kServer) ?? defaultServer;
  set serverUrl(String v) => _p.setString(_kServer, v.trim());

  String? get model => _p.getString(_kModel);
  set model(String? v) =>
      v == null ? _p.remove(_kModel) : _p.setString(_kModel, v);

  /// true = run the bundled model on the phone; false = send photos to server.py.
  bool get offline => _p.getBool(_kOffline) ?? true;
  set offline(bool v) => _p.setBool(_kOffline, v);

  int get dailyGoal => _p.getInt(_kGoal) ?? 2000;
  set dailyGoal(int v) => _p.setInt(_kGoal, v);

  List<LogEntry> get log {
    final raw = _p.getString(_kLog);
    if (raw == null) return [];
    return (jsonDecode(raw) as List).map((e) => LogEntry.fromJson(e)).toList();
  }

  List<LogEntry> get today {
    final now = DateTime.now();
    return log
        .where(
          (e) =>
              e.time.year == now.year &&
              e.time.month == now.month &&
              e.time.day == now.day,
        )
        .toList();
  }

  void addEntry(LogEntry e) => _save([...log, e]);

  void removeEntry(LogEntry e) =>
      _save(log.where((x) => x.time != e.time).toList());

  void _save(List<LogEntry> entries) {
    // Keep 30 days of history.
    final cutoff = DateTime.now().subtract(const Duration(days: 30));
    _p.setString(
      _kLog,
      jsonEncode(
        entries
            .where((e) => e.time.isAfter(cutoff))
            .map((e) => e.toJson())
            .toList(),
      ),
    );
  }
}
