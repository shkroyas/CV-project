// Which note is it? (ours, not in the paper). Pure logic, unit-tested; main.dart does the camera and voice.
// Spec: docs/denomination.md. Thresholds come from models.json -> classifier.

import 'models_config.dart';

/// Majority vote over the classifier's last [window] frames: a class counts once it has [votes]
/// frames with confidence >= [minConf]. Empty or unsure frames are "no vote".
class DenomTracker {
  final int window;
  final int votes;
  final double minConf;
  final Set<String> specials; // "none" / "multiple": need fewer votes at a lower confidence
  final int specialVotes;
  final double specialMinConf;
  final List<String?> _last = [];
  int unsureFrames = 0; // consecutive frames that settled on nothing

  DenomTracker(
    this.window,
    this.votes,
    this.minConf, {
    this.specials = const {},
    this.specialVotes = 3,
    this.specialMinConf = 0.45,
  });
  factory DenomTracker.of(ClassifierModel c) => DenomTracker(
    c.window,
    c.votes,
    c.minConf,
    specials: {
      for (final n in c.classes)
        if (n.none || n.multiple) n.name,
    },
    specialVotes: c.specialVotes,
    specialMinConf: c.specialMinConf,
  );

  /// Feed one frame's top-1 (null if none); returns the settled class name or null.
  String? add(String? name, double conf) {
    final special = name != null && specials.contains(name);
    _last.add(name != null && conf >= (special ? specialMinConf : minConf) ? name : null);
    if (_last.length > window) _last.removeAt(0);
    final counts = <String, int>{};
    for (final n in _last) {
      if (n != null) counts[n] = (counts[n] ?? 0) + 1;
    }
    for (final e in counts.entries) {
      if (e.value >= (specials.contains(e.key) ? specialVotes : votes)) {
        unsureFrames = 0;
        return e.key;
      }
    }
    unsureFrames++;
    return null;
  }

  void reset() {
    _last.clear();
    unsureFrames = 0;
  }
}

enum FlowMode { idle, identify, check }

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

/// A scan ran for [NoteFlow.scanTimeout] without finding anything.
class NothingFound extends FlowEvent {}

/// Back to the classifier (note taken away).
class BackToIdentify extends FlowEvent {}

/// Identify -> (Rs 1000) check -> back. See docs/denomination.md, "Phone app flow".
class NoteFlow {
  final ModelsConfig cfg;
  final DenomTracker _tracker;
  final Duration idleReturn;
  // scan only when asked (phone test 4): idle until startScan, one result per scan
  final bool scanOnRequest;
  final Duration scanTimeout;
  DateTime? _scanStart;
  final Map<String, int> _scanVotes = {};
  static const weakMinConf = 0.35;
  static const weakMinVotes = 10;

  late FlowMode mode = scanOnRequest ? FlowMode.idle : FlowMode.identify;
  String? _named; // last value announced in identify mode
  NoteClass? _checkNote; // named note that can be checked, until the next value
  DateTime? _lastFeature;

  NoteFlow(
    this.cfg, {
    this.idleReturn = const Duration(seconds: 10),
    this.scanOnRequest = false,
    this.scanTimeout = const Duration(seconds: 8),
  }) : _tracker = DenomTracker.of(cfg.classifier!);

  /// One classifier frame (top-1 name and confidence, or null for an empty frame).
  FlowEvent? onClassified(String? name, double conf, DateTime now) {
    if (mode != FlowMode.identify) return null; // idle, or late frames from before the model switch
    if (scanOnRequest && name != null && conf >= weakMinConf) {
      _scanVotes[name] = (_scanVotes[name] ?? 0) + 1;
    }
    final ev = _classified(name, conf, now);
    if (scanOnRequest) {
      if (ev != null) {
        mode = FlowMode.idle; // one result per scan
      } else if (now.difference(_scanStart ?? now) > scanTimeout) {
        mode = FlowMode.idle;
        return _weakAnswer() ?? NothingFound();
      }
    }
    return ev;
  }

  /// The user asked, so at the timeout a weak but consistent answer beats "no note found":
  /// the most frequent class with at least [weakMinVotes] frames at conf >= [weakMinConf] (phone test 6, Rs 5).
  FlowEvent? _weakAnswer() {
    final best = _scanVotes.entries.where((e) => e.value >= weakMinVotes).toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    if (best.isEmpty) return null;
    final note = cfg.classifier!.byName(best.first.key);
    if (note == null) return null;
    if (note.none) return NoNote();
    if (note.multiple) return MultipleNotes();
    final checkable = note.denom != null && cfg.hasCheck(note.denom!);
    _checkNote = checkable ? note : null;
    _named = note.name;
    return NamedNote(note, checkable);
  }

  /// Scan button / "scan" command: look for one note.
  void startScan(DateTime now) {
    _scanVotes.clear();
    mode = FlowMode.identify;
    _scanStart = now;
    _named = null;
    _checkNote = null;
    _tracker.reset();
  }

  FlowEvent? _classified(String? name, double conf, DateTime now) {
    final settled = _tracker.add(name, conf);
    if (settled == null) {
      // nothing confident for a while after a note was named: it was taken away
      if (_named != null && _tracker.unsureFrames >= cfg.classifier!.clearAfter) {
        _named = null;
        _checkNote = null;
        return NoNote();
      }
      return null;
    }
    if (settled == _named) return null;
    final note = cfg.classifier!.byName(settled);
    if (note == null) return null;
    if (note.none) {
      if (_named == null && !scanOnRequest) return null; // nothing was named yet: stay quiet
      _named = null; // the same note shown again is named again
      _checkNote = null;
      return NoNote();
    }
    _named = settled;
    if (note.multiple) {
      _checkNote = null;
      return MultipleNotes();
    }
    final denom = note.denom;
    final checkable = denom != null && cfg.hasCheck(denom);
    _checkNote = checkable ? note : null; // the check only starts when asked (requestCheck)
    return NamedNote(note, checkable);
  }

  /// True when the named note can be checked for fakes (the app shows a Check button).
  bool get canCheck => mode != FlowMode.check && _checkNote != null;

  /// "Check" button or voice command: start the genuine/fake check of the named note (null if none).
  StartCheck? requestCheck(DateTime now) {
    final note = _checkNote;
    if (!canCheck || note == null) return null;
    mode = FlowMode.check;
    _lastFeature = now;
    return StartCheck(note, note.denom!, cfg.firstSide(note.denom!));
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
    mode = scanOnRequest ? FlowMode.idle : FlowMode.identify;
    _named = null;
    _checkNote = null;
    _lastFeature = null;
    _tracker.reset();
  }
}
