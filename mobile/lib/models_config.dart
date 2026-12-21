// Reads assets/models/models.json (written by pipeline/s07_export.py).
// No hard-coded denominations, sides or classes: everything comes from this file.

import 'dart:convert';

import 'phone_rule.dart';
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

/// One class of the note classifier (from pipeline/d03_denom_export.py).
class NoteClass {
  final String name; // model class, e.g. fivehundred
  final String label; // e.g. Rs 500
  final int value; // e.g. 500
  final String? denom; // e.g. rs1000 when we can check this note for fakes, else null
  final bool none; // the "no note in view" class
  final bool multiple; // the "more than one note in view" class

  const NoteClass({
    required this.name,
    required this.label,
    required this.value,
    required this.denom,
    this.none = false,
    this.multiple = false,
  });

  factory NoteClass.fromJson(Map<String, dynamic> j) => NoteClass(
    name: j['name'] as String,
    label: (j['label'] as String?) ?? j['name'] as String,
    value: (j['value'] as num?)?.toInt() ?? 0,
    denom: j['denom'] as String?,
    none: (j['none'] as bool?) ?? false,
    multiple: (j['multiple'] as bool?) ?? false,
  );
}

/// The denomination classifier: which note is in front of the camera (ours, not in the paper).
/// A value counts once one class with confidence >= [minConf] wins [votes] of the last [window] frames.
class ClassifierModel {
  final String file;
  final String task; // classify
  final int imgsz;
  final double minConf;
  final int window;
  final int votes;
  final List<NoteClass> classes;
  // "no note" / "multiple" settle faster (phone test 2): [specialVotes] votes at conf >= [specialMinConf]
  final double specialMinConf;
  final int specialVotes;
  // after this many frames without a confident class, a named note counts as taken away
  final int clearAfter;

  const ClassifierModel({
    required this.file,
    required this.task,
    required this.imgsz,
    required this.minConf,
    required this.window,
    required this.votes,
    required this.classes,
    this.specialMinConf = 0.45,
    this.specialVotes = 3,
    this.clearAfter = 12,
  });

  factory ClassifierModel.fromJson(Map<String, dynamic> j) => ClassifierModel(
    file: j['file'] as String,
    task: (j['task'] as String?) ?? 'classify',
    imgsz: (j['imgsz'] as num?)?.toInt() ?? 224,
    minConf: (j['min_conf'] as num?)?.toDouble() ?? 0.6,
    window: (j['window'] as num?)?.toInt() ?? 5,
    votes: (j['votes'] as num?)?.toInt() ?? 4,
    classes: [for (final c in j['classes'] as List) NoteClass.fromJson(c as Map<String, dynamic>)],
    specialMinConf: (j['special_min_conf'] as num?)?.toDouble() ?? 0.45,
    specialVotes: (j['special_votes'] as num?)?.toInt() ?? 3,
    clearAfter: (j['clear_after'] as num?)?.toInt() ?? 12,
  );

  NoteClass? byName(String name) {
    for (final c in classes) {
      if (c.name == name) return c;
    }
    return null;
  }
}

class ModelsConfig {
  final Decision decision;
  final List<NoteModel> models;
  final ClassifierModel?
  classifier; // null: older models.json, the app starts straight in the check
  final Map<String, String> startSide; // denom -> side the check starts on (default: first side)
  final PhoneRule phoneRule; // app-only: FAKE needs strong evidence (lib/phone_rule.dart)

  const ModelsConfig(
    this.decision,
    this.models, [
    this.classifier,
    this.startSide = const {},
    this.phoneRule = const PhoneRule(),
  ]);

  factory ModelsConfig.fromJsonString(String s) {
    final j = jsonDecode(s) as Map<String, dynamic>;
    final c = j['classifier'] as Map<String, dynamic>?;
    return ModelsConfig(
      Decision.fromJson((j['decision'] as Map<String, dynamic>?) ?? const {}),
      [for (final m in j['models'] as List) NoteModel.fromJson(m as Map<String, dynamic>)],
      c == null ? null : ClassifierModel.fromJson(c),
      Map<String, String>.from((j['start_side'] as Map?) ?? const {}),
      PhoneRule.fromJson((j['decision'] as Map<String, dynamic>?) ?? const {}),
    );
  }

  /// Side the check starts on: start_side in models.json if that side exists, else the first side.
  String firstSide(String denom) {
    final sides = sidesFor(denom);
    final s = startSide[denom];
    return s != null && sides.contains(s) ? s : sides.first;
  }

  /// True when front/back models exist for this denomination, so the app can check it for fakes.
  bool hasCheck(String denom) => models.any((m) => m.denom == denom);

  /// Values of the notes that can be checked for fakes (e.g. [1000]), for the spoken hint.
  List<int> get checkedValues => [
    for (final c in classifier?.classes ?? const <NoteClass>[])
      if (c.denom != null && hasCheck(c.denom!)) c.value,
  ];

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
    final s = [
      for (final m in models)
        if (m.denom == denom) m.side,
    ];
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
