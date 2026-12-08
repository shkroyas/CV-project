// Reads assets/models/models.json (written by pipeline/s07_export.py).
// No hard-coded denominations, sides or classes: everything comes from this file.

import 'dart:convert';

import 'verdict.dart';

class NoteModel {
  final String id; // e.g. rs1000_front
  final String denom; // e.g. rs1000
  final String label; // e.g. Rs 1000
  final String side; // front / back
  final String file; // asset path of the .tflite
  final String task; // segment / detect
  final int imgsz;
  final List<String> classes;
  final List<String> features;

  const NoteModel({
    required this.id,
    required this.denom,
    required this.label,
    required this.side,
    required this.file,
    required this.task,
    required this.imgsz,
    required this.classes,
    required this.features,
  });

  factory NoteModel.fromJson(Map<String, dynamic> j) => NoteModel(
        id: j['id'] as String,
        denom: j['denom'] as String,
        label: (j['label'] as String?) ?? j['denom'] as String,
        side: j['side'] as String,
        file: j['file'] as String,
        task: (j['task'] as String?) ?? 'segment',
        imgsz: (j['imgsz'] as num?)?.toInt() ?? 640,
        classes: List<String>.from(j['classes'] as List? ?? const []),
        features: List<String>.from(j['features'] as List? ?? const []),
      );
}

class ModelsConfig {
  final Decision decision;
  final List<NoteModel> models;

  const ModelsConfig(this.decision, this.models);

  factory ModelsConfig.fromJsonString(String s) {
    final j = jsonDecode(s) as Map<String, dynamic>;
    return ModelsConfig(
      Decision.fromJson((j['decision'] as Map<String, dynamic>?) ?? const {}),
      [for (final m in j['models'] as List) NoteModel.fromJson(m as Map<String, dynamic>)],
    );
  }

  /// Denominations in file order, as (denom, label) pairs, without duplicates.
  List<MapEntry<String, String>> get denominations {
    final seen = <String, String>{};
    for (final m in models) {
      seen.putIfAbsent(m.denom, () => m.label);
    }
    return seen.entries.toList();
  }

  /// Sides available for a denomination, front first.
  List<String> sidesFor(String denom) {
    final s = [for (final m in models) if (m.denom == denom) m.side];
    s.sort((a, b) => a == b ? 0 : (a == 'front' ? -1 : (b == 'front' ? 1 : a.compareTo(b))));
    return s;
  }

  NoteModel? find(String denom, String side) {
    for (final m in models) {
      if (m.denom == denom && m.side == side) return m;
    }
    return null;
  }
}
