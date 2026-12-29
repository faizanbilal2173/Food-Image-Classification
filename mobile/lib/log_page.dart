import 'package:flutter/material.dart';

import 'store.dart';

class LogPage extends StatefulWidget {
  final Store store;
  const LogPage({super.key, required this.store});

  @override
  State<LogPage> createState() => _LogPageState();
}

class _LogPageState extends State<LogPage> {
  @override
  Widget build(BuildContext context) {
    final entries = widget.store.today.reversed.toList();
    final total = entries.fold<double>(0, (s, e) => s + e.kcal);
    return Scaffold(
      appBar: AppBar(title: const Text("Today's meals")),
      body: entries.isEmpty
          ? const Center(child: Text('Nothing logged yet today.'))
          : ListView(
              children: [
                ListTile(
                  title: const Text('Total'),
                  trailing: Text(
                    '${total.round()} kcal',
                    style: const TextStyle(
                      fontWeight: FontWeight.w700,
                      fontSize: 16,
                    ),
                  ),
                ),
                const Divider(height: 1),
                ...entries.map(
                  (e) => Dismissible(
                    key: ValueKey(e.time.toIso8601String()),
                    direction: DismissDirection.endToStart,
                    background: Container(
                      color: Theme.of(context).colorScheme.error,
                      alignment: Alignment.centerRight,
                      padding: const EdgeInsets.only(right: 20),
                      child: const Icon(Icons.delete, color: Colors.white),
                    ),
                    onDismissed: (_) =>
                        setState(() => widget.store.removeEntry(e)),
                    child: ListTile(
                      leading: const Icon(Icons.restaurant_menu),
                      title: Text(e.label),
                      subtitle: Text(
                        '${TimeOfDay.fromDateTime(e.time).format(context)} · ${e.portion}× serving',
                      ),
                      trailing: Text('${e.kcal.round()} kcal'),
                    ),
                  ),
                ),
                const Padding(
                  padding: EdgeInsets.all(16),
                  child: Text(
                    'Swipe left on a meal to delete it.',
                    style: TextStyle(color: Colors.grey),
                  ),
                ),
              ],
            ),
    );
  }
}
