import 'package:flutter/material.dart';

import 'api.dart';
import 'classifier.dart';
import 'store.dart';

class SettingsPage extends StatefulWidget {
  final Store store;
  const SettingsPage({super.key, required this.store});

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  late final _url = TextEditingController(text: widget.store.serverUrl);
  late final _goal = TextEditingController(
    text: widget.store.dailyGoal.toString(),
  );
  List<ModelInfo> _models = [];
  String? _model;
  String? _status;
  bool _ok = false;
  bool _testing = false;
  late bool _offline = widget.store.offline;
  String? _deviceModel;

  @override
  void initState() {
    super.initState();
    _model = widget.store.model;
    OnDeviceClassifier.load().then((c) {
      if (mounted) {
        setState(
          () => _deviceModel =
              '${c.modelName} · ${c.classes.length} dishes · ${c.precision}',
        );
      }
    });
    if (!_offline) _test();
  }

  Future<void> _test() async {
    setState(() {
      _testing = true;
      _status = null;
    });
    try {
      final (models, def) = await FoodApi(_url.text.trim()).models();
      setState(() {
        _models = models;
        if (_model != null && !models.any((m) => m.name == _model)) {
          _model = null;
        }
        _ok = true;
        _status =
            'Connected · ${models.length} model${models.length == 1 ? '' : 's'} available'
            '${def != null ? ' · server default: $def' : ''}';
      });
    } on ApiException catch (e) {
      setState(() {
        _ok = false;
        _models = [];
        _status = e.message;
      });
    } finally {
      setState(() => _testing = false);
    }
  }

  void _save() {
    widget.store.offline = _offline;
    widget.store.serverUrl = _url.text;
    widget.store.model = _model;
    widget.store.dailyGoal = int.tryParse(_goal.text) ?? 2000;
    Navigator.pop(context);
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Settings'),
        actions: [TextButton(onPressed: _save, child: const Text('Save'))],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Card(
            child: SwitchListTile(
              value: _offline,
              onChanged: (v) {
                setState(() => _offline = v);
                if (!v) _test();
              },
              title: const Text('On-device (offline)'),
              subtitle: Text(
                _offline
                    ? 'Photos are analyzed on this phone. No internet needed.\nModel: ${_deviceModel ?? 'loading…'}'
                    : 'Photos are sent to the server below.',
              ),
              isThreeLine: _offline,
            ),
          ),
          const SizedBox(height: 24),
          if (!_offline) ...[
            Text('Server', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            TextField(
              controller: _url,
              keyboardType: TextInputType.url,
              autocorrect: false,
              decoration: InputDecoration(
                border: const OutlineInputBorder(),
                labelText: 'Server address',
                hintText: Store.defaultServer,
                suffixIcon: IconButton(
                  icon: const Icon(Icons.refresh),
                  tooltip: 'Test connection',
                  onPressed: _test,
                ),
              ),
              onSubmitted: (_) => _test(),
            ),
            const SizedBox(height: 8),
            if (_testing)
              const LinearProgressIndicator()
            else if (_status != null)
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(
                    _ok ? Icons.check_circle : Icons.error_outline,
                    size: 18,
                    color: _ok ? Colors.green : scheme.error,
                  ),
                  const SizedBox(width: 6),
                  Expanded(child: Text(_status!)),
                ],
              ),
            const SizedBox(height: 8),
            Text(
              'Simulator: http://localhost:8000. Real phone: start the server with '
              '"python server.py --host 0.0.0.0" and enter http://<your Mac\'s IP>:8000 (same Wi-Fi).',
              style: TextStyle(color: scheme.onSurfaceVariant, fontSize: 13),
            ),
            const SizedBox(height: 24),
            Text('Model', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            DropdownButtonFormField<String?>(
              initialValue: _model,
              isExpanded: true,
              decoration: const InputDecoration(border: OutlineInputBorder()),
              items: [
                const DropdownMenuItem(
                  value: null,
                  child: Text('Server default (most dishes)'),
                ),
                ..._models.map(
                  (m) => DropdownMenuItem(
                    value: m.name,
                    child: Text(m.title, overflow: TextOverflow.ellipsis),
                  ),
                ),
              ],
              onChanged: (v) => setState(() => _model = v),
            ),
            const SizedBox(height: 24),
          ],
          Text(
            'Daily calorie goal',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const SizedBox(height: 8),
          TextField(
            controller: _goal,
            keyboardType: TextInputType.number,
            decoration: const InputDecoration(
              border: OutlineInputBorder(),
              suffixText: 'kcal',
            ),
          ),
        ],
      ),
    );
  }
}
