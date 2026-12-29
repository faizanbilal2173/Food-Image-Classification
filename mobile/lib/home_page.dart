import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'api.dart';
import 'classifier.dart';
import 'log_page.dart';
import 'settings_page.dart';
import 'store.dart';

class HomePage extends StatefulWidget {
  final Store store;
  const HomePage({super.key, required this.store});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final _picker = ImagePicker();
  File? _image;
  double _portion = 1.0;
  bool _loading = false;
  String? _error;
  Prediction? _result;
  Candidate? _chosen; // the dish the user confirmed (defaults to top-1)

  Store get store => widget.store;

  Future<void> _pick(ImageSource source) async {
    try {
      final x = await _picker.pickImage(
        source: source,
        maxWidth: 1280,
        maxHeight: 1280,
        imageQuality: 88,
      );
      if (x == null) return;
      setState(() {
        _image = File(x.path);
        _result = null;
        _chosen = null;
      });
      await _analyze();
    } catch (e) {
      setState(
        () => _error = source == ImageSource.camera
            ? 'Could not open the camera ($e). On the simulator, use Gallery instead.'
            : 'Could not open the photo library ($e).',
      );
    }
  }

  Future<void> _analyze() async {
    if (_image == null) return;
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final r = store.offline
          ? await (await OnDeviceClassifier.load()).predict(
              _image!,
              portion: _portion,
            )
          : await FoodApi(
              store.serverUrl,
            ).predict(_image!, portion: _portion, model: store.model);
      final keep = _chosen == null
          ? null
          : r.topk.where((c) => c.food == _chosen!.food).firstOrNull;
      setState(() {
        _result = r;
        _chosen = keep ?? r.topk.first;
      });
    } on ApiException catch (e) {
      setState(() => _error = e.message);
    } catch (e) {
      setState(() => _error = 'Could not analyze this photo: $e');
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  void _addToLog() {
    final c = _chosen!;
    store.addEntry(LogEntry(c.label, c.kcal, _portion, DateTime.now()));
    setState(() {});
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Added ${c.label} · ${c.kcal.round()} kcal to today'),
      ),
    );
  }

  void _reset() => setState(() {
    _image = null;
    _result = null;
    _chosen = null;
    _error = null;
  });

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Calorie Estimator'),
        actions: [
          IconButton(
            tooltip: 'Settings',
            icon: const Icon(Icons.settings_outlined),
            onPressed: () async {
              await Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => SettingsPage(store: store)),
              );
              setState(() {});
            },
          ),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 32),
          children: [
            _TodayCard(
              store: store,
              onOpen: () async {
                await Navigator.push(
                  context,
                  MaterialPageRoute(builder: (_) => LogPage(store: store)),
                );
                setState(() {});
              },
            ),
            const SizedBox(height: 16),
            if (_image == null) _pickerCard(scheme) else _imageCard(),
            const SizedBox(height: 16),
            _portionCard(),
            if (_loading)
              const Padding(
                padding: EdgeInsets.all(24),
                child: Center(child: CircularProgressIndicator()),
              ),
            if (_error != null) _errorCard(scheme),
            if (_result != null && !_loading) _resultCard(scheme),
          ],
        ),
      ),
    );
  }

  Widget _pickerCard(ColorScheme scheme) => Card(
    child: Padding(
      padding: const EdgeInsets.all(24),
      child: Column(
        children: [
          Icon(Icons.restaurant, size: 56, color: scheme.primary),
          const SizedBox(height: 12),
          Text(
            'Photograph your meal',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const SizedBox(height: 4),
          Text(
            'A CNN identifies the dish and estimates its calories.',
            textAlign: TextAlign.center,
            style: TextStyle(color: scheme.onSurfaceVariant),
          ),
          const SizedBox(height: 20),
          Row(
            children: [
              Expanded(
                child: FilledButton.icon(
                  onPressed: () => _pick(ImageSource.camera),
                  icon: const Icon(Icons.photo_camera),
                  label: const Text('Camera'),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: () => _pick(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library_outlined),
                  label: const Text('Gallery'),
                ),
              ),
            ],
          ),
        ],
      ),
    ),
  );

  Widget _imageCard() => Card(
    clipBehavior: Clip.antiAlias,
    child: Stack(
      children: [
        AspectRatio(
          aspectRatio: 4 / 3,
          child: Image.file(_image!, fit: BoxFit.cover),
        ),
        Positioned(
          right: 8,
          top: 8,
          child: Row(
            children: [
              IconButton.filledTonal(
                tooltip: 'Retake',
                onPressed: () => _pick(ImageSource.camera),
                icon: const Icon(Icons.photo_camera),
              ),
              const SizedBox(width: 4),
              IconButton.filledTonal(
                tooltip: 'Choose another',
                onPressed: () => _pick(ImageSource.gallery),
                icon: const Icon(Icons.photo_library_outlined),
              ),
              const SizedBox(width: 4),
              IconButton.filledTonal(
                tooltip: 'Clear',
                onPressed: _reset,
                icon: const Icon(Icons.close),
              ),
            ],
          ),
        ),
      ],
    ),
  );

  Widget _portionCard() => Card(
    child: Padding(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'Portion: ${_portion.toStringAsFixed(_portion == _portion.roundToDouble() ? 0 : 2)}× typical serving',
            style: Theme.of(context).textTheme.titleSmall,
          ),
          Slider(
            value: _portion,
            min: 0.25,
            max: 3,
            divisions: 11,
            label: '$_portion×',
            onChanged: (v) => setState(() => _portion = v),
            onChangeEnd: (_) => _analyze(),
          ),
        ],
      ),
    ),
  );

  Widget _errorCard(ColorScheme scheme) => Card(
    color: scheme.errorContainer,
    child: Padding(
      padding: const EdgeInsets.all(16),
      child: Row(
        children: [
          Icon(Icons.error_outline, color: scheme.onErrorContainer),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              _error!,
              style: TextStyle(color: scheme.onErrorContainer),
            ),
          ),
        ],
      ),
    ),
  );

  Widget _resultCard(ColorScheme scheme) {
    final r = _result!;
    final c = _chosen!;
    final text = Theme.of(context).textTheme;
    final isTop = c.food == r.food;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        isTop ? 'DETECTED DISH' : 'YOUR CHOICE',
                        style: text.labelSmall?.copyWith(
                          letterSpacing: 1.2,
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                      Text(
                        c.label,
                        style: text.headlineSmall?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      if (isTop)
                        Text(
                          '${r.servingDesc} · ~${r.servingG.round()} g · ${r.kcalPer100g.round()} kcal/100 g',
                          style: TextStyle(color: scheme.onSurfaceVariant),
                        ),
                    ],
                  ),
                ),
                Column(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [
                    Text(
                      '${c.kcal.round()}',
                      style: text.displaySmall?.copyWith(
                        color: scheme.primary,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    Text(
                      'kcal',
                      style: TextStyle(color: scheme.onSurfaceVariant),
                    ),
                  ],
                ),
              ],
            ),
            const SizedBox(height: 12),
            Row(
              children: [
                Expanded(
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(4),
                    child: LinearProgressIndicator(
                      value: c.prob,
                      minHeight: 8,
                      color: Colors.green.shade600,
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Text('${(c.prob * 100).toStringAsFixed(1)}%'),
              ],
            ),
            if (r.confidence < 0.4) ...[
              const SizedBox(height: 10),
              Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: Colors.amber.withValues(alpha: 0.15),
                  borderRadius: BorderRadius.circular(8),
                ),
                child: const Text(
                  'Low confidence: this dish may not be one the model knows. Tap the right one below if you see it.',
                ),
              ),
            ],
            const SizedBox(height: 16),
            Text('Top predictions (tap to correct)', style: text.titleSmall),
            const SizedBox(height: 4),
            ...r.topk.map((t) => _candidateTile(t, scheme)),
            const SizedBox(height: 12),
            SizedBox(
              width: double.infinity,
              child: FilledButton.icon(
                onPressed: _addToLog,
                icon: const Icon(Icons.add),
                label: const Text("Add to today's log"),
              ),
            ),
            const SizedBox(height: 8),
            Text(
              'Probability-weighted estimate: ${r.kcalExpected.round()} kcal · model ${r.model} (${r.numClasses} dishes). '
              'Calories are approximate values for a typical serving.',
              style: text.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
            ),
          ],
        ),
      ),
    );
  }

  Widget _candidateTile(Candidate t, ColorScheme scheme) {
    final selected = t.food == _chosen?.food;
    return InkWell(
      borderRadius: BorderRadius.circular(8),
      onTap: () => setState(() => _chosen = t),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 6, horizontal: 4),
        child: Column(
          children: [
            Row(
              children: [
                Icon(
                  selected
                      ? Icons.radio_button_checked
                      : Icons.radio_button_off,
                  size: 18,
                  color: scheme.primary,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    t.label,
                    style: TextStyle(
                      fontWeight: selected ? FontWeight.w600 : null,
                    ),
                  ),
                ),
                SizedBox(
                  width: 56,
                  child: Text(
                    '${(t.prob * 100).toStringAsFixed(1)}%',
                    textAlign: TextAlign.right,
                  ),
                ),
                SizedBox(
                  width: 72,
                  child: Text(
                    '${t.kcal.round()} kcal',
                    textAlign: TextAlign.right,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 4),
            ClipRRect(
              borderRadius: BorderRadius.circular(2),
              child: LinearProgressIndicator(
                value: t.prob,
                minHeight: 3,
                backgroundColor: scheme.surfaceContainerHighest,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _TodayCard extends StatelessWidget {
  final Store store;
  final VoidCallback onOpen;
  const _TodayCard({required this.store, required this.onOpen});

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final entries = store.today;
    final total = entries.fold<double>(0, (s, e) => s + e.kcal);
    final goal = store.dailyGoal;
    return Card(
      color: scheme.primaryContainer,
      child: InkWell(
        borderRadius: BorderRadius.circular(12),
        onTap: onOpen,
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Text('Today', style: Theme.of(context).textTheme.titleMedium),
                  const Spacer(),
                  Text(
                    '${entries.length} meal${entries.length == 1 ? '' : 's'}',
                    style: TextStyle(color: scheme.onPrimaryContainer),
                  ),
                  Icon(Icons.chevron_right, color: scheme.onPrimaryContainer),
                ],
              ),
              const SizedBox(height: 6),
              Text.rich(
                TextSpan(
                  children: [
                    TextSpan(
                      text: '${total.round()}',
                      style: Theme.of(context).textTheme.headlineMedium
                          ?.copyWith(fontWeight: FontWeight.w800),
                    ),
                    TextSpan(text: ' / $goal kcal'),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              ClipRRect(
                borderRadius: BorderRadius.circular(4),
                child: LinearProgressIndicator(
                  value: (total / goal).clamp(0, 1).toDouble(),
                  minHeight: 8,
                  color: total > goal ? scheme.error : scheme.primary,
                  backgroundColor: scheme.surface.withValues(alpha: 0.6),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
