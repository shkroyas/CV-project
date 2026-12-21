// Voice + haptic guidance so the app can be used without looking at the screen.
// VoiceAnnouncer decides WHAT to say and WHEN (pure logic, unit-tested);
// VoiceGuide does the speaking (flutter_tts) and the vibration (HapticFeedback).

import 'package:flutter/services.dart' show HapticFeedback;
import 'package:flutter_tts/flutter_tts.dart';

import 'models_config.dart';
import 'verdict.dart';

enum VoiceLang { en, ne }

/// What the app says. Kept short so one phrase finishes before the next verdict.
class Phrases {
  static String verdict(VoiceLang lang, Verdict v, int found, int total) => switch ((lang, v)) {
    (VoiceLang.en, Verdict.genuine) => 'Genuine. $found of $total features.',
    (VoiceLang.en, Verdict.fake) => 'Warning. Fake note.',
    (VoiceLang.en, Verdict.uncertain) => 'Hold steady.',
    (VoiceLang.ne, Verdict.genuine) => 'असली नोट। $total मध्ये $found सुरक्षा चिन्ह।',
    (VoiceLang.ne, Verdict.fake) => 'सावधान। नक्कली नोट।',
    (VoiceLang.ne, Verdict.uncertain) => 'नोट स्थिर राख्नुहोस्।',
  };

  static String flip(VoiceLang lang) => switch (lang) {
    VoiceLang.en => 'Still checking. Try flipping the note and switching side.',
    VoiceLang.ne => 'अझै जाँच हुँदैछ। नोट पल्टाएर अर्को पाटो छान्नुहोस्।',
  };

  /// The note's value. Checkable notes also say that the check starts; the rest say which notes we can check.
  static String note(
    VoiceLang lang,
    NoteClass n, {
    required bool checkable,
    required List<int> checked,
    String side = 'front',
  }) {
    final v = lang == VoiceLang.ne ? devanagari(n.value) : '${n.value}';
    final list = checked
        .map((c) => lang == VoiceLang.ne ? devanagari(c) : '$c')
        .join(lang == VoiceLang.ne ? ' र ' : ' and ');
    return switch ((lang, checkable)) {
      (VoiceLang.en, true) =>
        side == 'front' ? '$v rupees. Checking front side.' : '$v rupees. Show the $side side.',
      (VoiceLang.en, false) =>
        checked.isEmpty ? '$v rupees.' : '$v rupees. Fake check only for $list rupee notes.',
      (VoiceLang.ne, true) =>
        side == 'front'
            ? '$v रुपैयाँ। अगाडिको पाटो जाँच हुँदैछ।'
            : '$v रुपैयाँ। पछाडिको पाटो देखाउनुहोस्।',
      (VoiceLang.ne, false) =>
        checked.isEmpty ? '$v रुपैयाँ।' : '$v रुपैयाँ। नक्कली जाँच $list को नोटमा मात्र।',
    };
  }

  static String multiple(VoiceLang lang) => switch (lang) {
    VoiceLang.en => 'Multiple notes. Show one note at a time.',
    VoiceLang.ne => 'धेरै नोट। एक पटकमा एउटा नोट देखाउनुहोस्।',
  };

  static String noNote(VoiceLang lang) => switch (lang) {
    VoiceLang.en => 'No note.',
    VoiceLang.ne => 'नोट छैन।',
  };

  static String notUnderstood(VoiceLang lang) => switch (lang) {
    VoiceLang.en => 'Sorry, say that again.',
    VoiceLang.ne => 'माफ गर्नुहोस्, फेरि भन्नुहोस्।',
  };

  /// "front" / "back" said while no checkable note is in view.
  static String noSide(VoiceLang lang, List<int> checked) {
    final v = checked.isEmpty
        ? ''
        : (lang == VoiceLang.ne ? devanagari(checked.first) : '${checked.first}');
    return switch (lang) {
      VoiceLang.en => 'Show a $v rupee note first.',
      VoiceLang.ne => 'पहिले $v को नोट देखाउनुहोस्।',
    };
  }

  /// A note we can check was named: tell how to start the check (it never starts by itself).
  static String offerCheck(VoiceLang lang, NoteClass n) => switch (lang) {
    VoiceLang.en => '${n.value} rupees. To check it, say check, or tap Check.',
    VoiceLang.ne => '${devanagari(n.value)} रुपैयाँ। जाँच्न "जाँच" भन्नुहोस् वा Check थिच्नुहोस्।',
  };

  static String askScan(VoiceLang lang) => switch (lang) {
    VoiceLang.en => 'Say scan, or tap Scan, to find a note.',
    VoiceLang.ne => 'नोट खोज्न "खोज" भन्नुहोस् वा Scan थिच्नुहोस्।',
  };

  static String scanning(VoiceLang lang) => switch (lang) {
    VoiceLang.en => 'Scanning.',
    VoiceLang.ne => 'खोज्दैछ।',
  };

  static String nothingFound(VoiceLang lang) => switch (lang) {
    VoiceLang.en => 'No note found.',
    VoiceLang.ne => 'कुनै नोट भेटिएन।',
  };

  static String showNote(VoiceLang lang) => switch (lang) {
    VoiceLang.en => 'Show a note.',
    VoiceLang.ne => 'नोट देखाउनुहोस्।',
  };

  static String devanagari(int n) => '$n'.split('').map((d) => '०१२३४५६७८९'[int.parse(d)]).join();

  static String side(VoiceLang lang, String side) => switch ((lang, side)) {
    (VoiceLang.ne, 'front') => 'अगाडिको पाटो।',
    (VoiceLang.ne, 'back') => 'पछाडिको पाटो।',
    (VoiceLang.ne, _) => side,
    (_, _) => '${side[0].toUpperCase()}${side.substring(1)} side.',
  };
}

/// At most one note-name phrase per [gap] (phone test 2: the voice was "too responsive").
/// A phrase offered inside the gap waits; when the gap is over only the LATEST waiting phrase is said,
/// so quick changes (hand moving, note half in view) never queue up. A phrase is never said twice in a row.
class PhraseGate {
  final Duration gap;
  String? _last;
  String? _pending;
  DateTime? _lastAt;

  PhraseGate({this.gap = const Duration(milliseconds: 3000)});

  /// Returns the phrase to say now, or null (then it waits for [tick]).
  String? offer(String text, DateTime now) {
    if (text == _last) {
      _pending = null;
      return null;
    }
    if (_lastAt == null || now.difference(_lastAt!) >= gap) return _say(text, now);
    _pending = text;
    return null;
  }

  /// Call on every frame; returns a waiting phrase once the gap is over.
  String? tick(DateTime now) {
    final p = _pending;
    if (p == null || _lastAt == null || now.difference(_lastAt!) < gap) return null;
    return _say(p, now);
  }

  /// Something else was said (verdict, side change): keep the gap from it, forget what was waiting.
  void spokeElsewhere(DateTime now) {
    _lastAt = now;
    _pending = null;
    _last = null;
  }

  String _say(String text, DateTime now) {
    _last = text;
    _lastAt = now;
    _pending = null;
    return text;
  }
}

/// Kind of announcement, so the caller can pick a matching vibration.
enum Cue { genuine, fake, holdSteady, flip }

/// Debounce rules (our own choice, not from the paper):
/// - speak only when the smoothed verdict CHANGES and has stayed the same for [settle];
/// - never start a new phrase within [minGap] of the last one;
/// - while it stays "Hold steady", remind every [reminder], suggesting a flip.
/// The verdict is already a 5-frame majority vote (VerdictSmoother); this adds a time-based guard on top.
class VoiceAnnouncer {
  final Duration settle;
  final Duration fakeSettle; // FAKE must hold this long (>= settle): a wrong "fake" is the worst error
  final Duration minGap;
  final Duration reminder;

  Verdict? _spoken; // last verdict we announced
  Verdict? _pending;
  DateTime? _pendingSince;
  DateTime? _lastSpoke;

  VoiceAnnouncer({
    this.settle = const Duration(milliseconds: 600),
    Duration? fakeSettle,
    this.minGap = const Duration(milliseconds: 2500),
    this.reminder = const Duration(seconds: 8),
  }) : fakeSettle = fakeSettle ?? settle;

  /// Feed every smoothed verdict; returns the cue to announce now, or null.
  Cue? update(Verdict v, DateTime now) {
    if (v != _pending) {
      _pending = v;
      _pendingSince = now;
    }
    final stable = now.difference(_pendingSince!) >= (v == Verdict.fake ? fakeSettle : settle);
    final gapOk = _lastSpoke == null || now.difference(_lastSpoke!) >= minGap;
    if (!stable || !gapOk) return null;

    if (v != _spoken) {
      _spoken = v;
      _lastSpoke = now;
      return switch (v) {
        Verdict.genuine => Cue.genuine,
        Verdict.fake => Cue.fake,
        Verdict.uncertain => Cue.holdSteady,
      };
    }
    if (v == Verdict.uncertain && now.difference(_lastSpoke!) >= reminder) {
      _lastSpoke = now;
      return Cue.flip;
    }
    return null;
  }

  /// After a side/model switch: the next stable verdict is announced again.
  void reset() {
    _spoken = null;
    _pending = null;
    _pendingSince = null;
  }

  /// Something else was just said (e.g. "Back side"); keep the gap from it.
  void markSpoken(DateTime now) => _lastSpoke = now;
}

/// Speaks and vibrates. Falls back to English if the phone has no Nepali voice.
/// Slower than the engine default: phone test 2 found 0.5 too fast to follow (ours).
const speechRate = 0.4;

class VoiceGuide {
  final FlutterTts _tts = FlutterTts();
  VoiceLang lang = VoiceLang.en;
  bool enabled = true;
  bool nepaliAvailable = false;

  Future<void> init() async {
    try {
      nepaliAvailable = (await _tts.isLanguageAvailable('ne-NP')) == true;
      await _tts.setSpeechRate(speechRate);
      await _tts.awaitSpeakCompletion(false);
      await _applyLang();
    } catch (_) {
      // No TTS engine: the app still works with haptics and the visual banner.
    }
  }

  /// Returns false if Nepali was asked for but no Nepali voice is installed.
  Future<bool> setLang(VoiceLang l) async {
    if (l == VoiceLang.ne && !nepaliAvailable) return false;
    lang = l;
    await _applyLang();
    return true;
  }

  Future<void> _applyLang() => _tts.setLanguage(lang == VoiceLang.ne ? 'ne-NP' : 'en-US');

  String? lastText; // for the "repeat" command

  Future<void> say(String text) async {
    lastText = text;
    if (!enabled) return;
    await _tts.stop(); // newest information wins; don't queue stale verdicts
    await _tts.speak(text);
  }

  Future<void> cue(Cue c, {required int found, required int total}) async {
    await _vibrate(c);
    final text = switch (c) {
      Cue.genuine => Phrases.verdict(lang, Verdict.genuine, found, total),
      Cue.fake => Phrases.verdict(lang, Verdict.fake, found, total),
      Cue.holdSteady => Phrases.verdict(lang, Verdict.uncertain, found, total),
      Cue.flip => Phrases.flip(lang),
    };
    await say(text);
  }

  /// Distinct patterns so the verdict is clear even with sound off:
  /// genuine = one medium tap, fake = three heavy taps, hold/flip = one light tick.
  Future<void> _vibrate(Cue c) async {
    switch (c) {
      case Cue.genuine:
        await HapticFeedback.mediumImpact();
      case Cue.fake:
        for (var i = 0; i < 3; i++) {
          await HapticFeedback.heavyImpact();
          await Future<void>.delayed(const Duration(milliseconds: 150));
        }
      case Cue.holdSteady:
      case Cue.flip:
        await HapticFeedback.selectionClick();
    }
  }

  /// Before listening for a command: the app must not hear its own voice.
  Future<void> stop() => _tts.stop();

  Future<void> dispose() => _tts.stop();
}
