// Which note is it? (ours, not in the paper). Pure logic, unit-tested; main.dart does the camera and voice.
// Spec: docs/denomination.md. Thresholds come from models.json -> classifier.

import 'models_config.dart';

/// Majority vote over the classifier's last [window] frames: a class counts once it has [votes]
/// frames with confidence >= [minConf]. Empty or unsure frames are "no vote".
class DenomTracker {
  final int window;
  final int votes;
  final double minConf;
  final List<String?> _last = [];

  DenomTracker(this.window, this.votes, this.minConf);
  factory DenomTracker.of(ClassifierModel c) => DenomTracker(c.window, c.votes, c.minConf);

  /// Feed one frame's top-1 (null if none); returns the settled class name or null.
  String? add(String? name, double conf) {
    _last.add(name != null && conf >= minConf ? name : null);
    if (_last.length > window) _last.removeAt(0);
    final counts = <String, int>{};
    for (final n in _last) {
      if (n != null) counts[n] = (counts[n] ?? 0) + 1;
    }
    for (final e in counts.entries) {
      if (e.value >= votes) return e.key;
    }
    return null;
  }

  void reset() => _last.clear();
}

enum FlowMode { identify, check }

sealed class FlowEvent {}

/// A new value settled. [checkable] false: we can only name it (no fake data for this note).
class NamedNote extends FlowEvent {
  final NoteClass note;
  final bool checkable;
  NamedNote(this.note, this.checkable);
}

/// Switch to the genuine/fake check for [denom], starting with [side].
class StartCheck extends FlowEvent {
  final NoteClass note;
  final String denom;
  final String side;
  StartCheck(this.note, this.denom, this.side);
}

/// More than one note in view: say so instead of guessing one value.
class MultipleNotes extends FlowEvent {}

/// The note was taken away (classifier settled on "no note").
class NoNote extends FlowEvent {}

/// Back to the classifier (note taken away).
class BackToIdentify extends FlowEvent {}

/// Identify -> (Rs 1000) check -> back. See docs/denomination.md, "Phone app flow".
class NoteFlow {
  final ModelsConfig cfg;
  final DenomTracker _tracker;
  final Duration idleReturn;

  FlowMode mode = FlowMode.identify;
  String? _named; // last value announced in identify mode
  DateTime? _lastFeature;

  NoteFlow(this.cfg, {this.idleReturn = const Duration(seconds: 10)})
    : _tracker = DenomTracker.of(cfg.classifier!);

  /// One classifier frame (top-1 name and confidence, or null for an empty frame).
  FlowEvent? onClassified(String? name, double conf, DateTime now) {
    if (mode != FlowMode.identify) return null; // late frames from before the model switch
    final settled = _tracker.add(name, conf);
    if (settled == null || settled == _named) return null;
    final note = cfg.classifier!.byName(settled);
    if (note == null) return null;
    if (note.none) {
      if (_named == null) return null; // nothing was named yet: stay quiet
      _named = null; // the same note shown again is named again
      return NoNote();
    }
    _named = settled;
    if (note.multiple) return MultipleNotes();
    final denom = note.denom;
    if (denom != null && cfg.hasCheck(denom)) {
      mode = FlowMode.check;
      _lastFeature = now;
      return StartCheck(note, denom, cfg.sidesFor(denom).first);
    }
    return NamedNote(note, false);
  }

  /// One frame of the Rs 1000 model: how many security-feature detections it had.
  FlowEvent? onCheckFrame(int detections, DateTime now) {
    if (mode != FlowMode.check) return null;
    if (detections > 0) {
      _lastFeature = now;
      return null;
    }
    if (now.difference(_lastFeature ?? now) > idleReturn) {
      newNote();
      return BackToIdentify();
    }
    return null;
  }

  /// "New note" button, or after [BackToIdentify]: the next value is announced even if it is the same.
  void newNote() {
    mode = FlowMode.identify;
    _named = null;
    _lastFeature = null;
    _tracker.reset();
  }
}
